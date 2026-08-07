import os
import time
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    confusion_matrix
)

import plotly.graph_objects as go

from sqlalchemy import create_engine, text
from dotenv import load_dotenv

import scipy.stats as stats
import copy  # Нужен для глубокого копирования базовой модели

load_dotenv()

st.set_page_config(page_title="Антифрод — self-learning", layout="wide")
st.title("Обнаружение мошенничества")

_HAS_AUTORE = False

# optional LightGBM
has_lightgbm = False
try:
    import lightgbm as lgb  # type: ignore
    has_lightgbm = True
except Exception:
    has_lightgbm = False

# ---------------- Sidebar ----------------
st.sidebar.header("Параметры")
upload = st.sidebar.file_uploader("Загрузить CSV-файл", type=["csv"], key="upload_csv")
test_size = st.sidebar.slider("Доля тестовой выборки", 0.1, 0.5, 0.3, 0.05, key="test_size_sidebar")
random_state = st.sidebar.number_input("Random state", value=42, step=1, key="random_state_sidebar")

model_choices = ["Logistic Regression", "Random Forest", "SVM", "KNN", "Gradient Boosting"]
if has_lightgbm:
    model_choices.append("LightGBM (если установлен)")

models_to_run = st.sidebar.multiselect("Выберите модели для обучения", model_choices, default=[], key="models_to_run_sidebar")

st.sidebar.markdown("**Производительность**")
max_train_samples = st.sidebar.number_input("Максимум образцов для обучения (0 = без ограничения)", value=50000, step=1000, key="max_train_samples")
use_subsample = st.sidebar.checkbox("Субсемплирование тяжёлых моделей (SVM/KNN)", value=True, key="use_subsample")
subsample_frac = st.sidebar.slider("Доля при субсемплирования", 0.1, 1.0, 0.5, 0.05, key="subsample_frac")

# блокируем запуск ручного обучения и кнопку закрыть, если автопоток активен
run_button = st.sidebar.button("Обучить и оценить модели последовательно", key="run_models", disabled=st.session_state.get("streaming", False))

if st.sidebar.button("Закрыть приложение", key="close_app"):
    st.session_state["streaming"] = False
    st.session_state["app_closed"] = True

# ---------------- session state init ----------------
if "results" not in st.session_state:
    st.session_state["results"] = {}
if "train_data" not in st.session_state:
    st.session_state["train_data"] = None
if "batches" not in st.session_state:
    st.session_state["batches"] = []
if "monitoring" not in st.session_state:
    st.session_state["monitoring"] = []
if "proposals" not in st.session_state:
    st.session_state["proposals"] = []
if "deployed" not in st.session_state:
    st.session_state["deployed"] = {}
if "history" not in st.session_state:
    st.session_state["history"] = {}
if "baseline_models" not in st.session_state:
    st.session_state["baseline_models"] = {}
if "experiment_history" not in st.session_state:
    st.session_state["experiment_history"] = {}
if "historical_experts" not in st.session_state:
    st.session_state["historical_experts"] = []
if "stream_static_baselines" not in st.session_state:
    st.session_state["stream_static_baselines"] = {}
if "stream_chart_history" not in st.session_state:
    st.session_state["stream_chart_history"] = {}

# autostream state
if "streaming" not in st.session_state:
    st.session_state["streaming"] = False
if "stream_interval" not in st.session_state:
    st.session_state["stream_interval"] = 300 #тут 300 сек поставить, было 60
if "processed_batches_count" not in st.session_state:
    st.session_state["processed_batches_count"] = 0
if "last_stream_id" not in st.session_state:
    st.session_state["last_stream_id"] = 0
if "last_stream_offset" not in st.session_state:
    st.session_state["last_stream_offset"] = 0
if "db_url" not in st.session_state:
    st.session_state["db_url"] = os.getenv("DATABASE_URL", "")
if "next_poll_at" not in st.session_state:
    st.session_state["next_poll_at"] = 0.0
if "accuracy_delta_threshold" not in st.session_state:
    st.session_state["accuracy_delta_threshold"] = 0.01

# seed monitor_widget key to avoid "created with default value" warning
if "monitor_widget" not in st.session_state:
    st.session_state["monitor_widget"] = st.session_state.get("monitoring", [])[:3]

# store accepted proposal ids so UI hides accepted instantly (must be json-serializable -> list)
if "accepted_props" not in st.session_state:
    st.session_state["accepted_props"] = []

if "preproc_applied" not in st.session_state:
    st.session_state["preproc_applied"] = False

# --- Инициализация переменных для потока ---
if "drift_detected" not in st.session_state:
    st.session_state["drift_detected"] = False
if "drift_info" not in st.session_state:
    st.session_state["drift_info"] = []
if "next_run_at" not in st.session_state:
    st.session_state["next_run_at"] = 0.0
if "stream_iteration" not in st.session_state:
    st.session_state["stream_iteration"] = 0
if "stream_interval" not in st.session_state:
    st.session_state["stream_interval"] = 10  # Начальное значение 10 сек
# -------------------------------------------

# ==================== GLOBAL APP CLOSE GUARD ====================

if st.session_state.get("app_closed", False):
    st.markdown(
        """
        <div style="text-align:center; padding:80px;">
            <h1>Приложение завершено</h1>
            <p>Все процессы остановлены.</p>
            <p>Вы можете закрыть вкладку браузера.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.stop()

# ---------------- helpers ----------------
@st.cache_data
def load_df(filelike):
    return pd.read_csv(filelike)

def safe_to_numeric(series):
    return pd.to_numeric(series, errors='coerce').fillna(0)

def compute_metrics(y_true, y_pred, y_score):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        roc_auc = roc_auc_score(y_true, y_score)
    except Exception:
        roc_auc = float("nan")
    try:
        pr_auc = average_precision_score(y_true, y_score)
    except Exception:
        pr_auc = float("nan")
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": roc_auc, "pr_auc": pr_auc}

def instantiate_model(name):
    if name == "Logistic Regression":
        # 10000 итераций гарантируют сходимость даже на сложных смещенных подвыборках
        return LogisticRegression(max_iter=10000, class_weight="balanced", random_state=random_state)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=random_state, n_jobs=-1)
    if name == "SVM":
        return SVC(probability=True, class_weight="balanced", random_state=random_state)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    if name == "Gradient Boosting":
        return HistGradientBoostingClassifier(max_iter=200, early_stopping=True, random_state=random_state)
    if name == "LightGBM (если установлен)" and has_lightgbm:
        return lgb.LGBMClassifier(n_estimators=200, random_state=random_state)
    return None

def plotly_roc(y_true, y_score, title):
    try:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC={auc:.4f}"))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", line=dict(dash="dash"), showlegend=False))
        fig.update_layout(title=title, xaxis_title="FPR", yaxis_title="TPR", height=420)
        return fig
    except Exception:
        fig = go.Figure()
        fig.add_annotation(text="ROC: error", x=0.5, y=0.5, showarrow=False)
        return fig

def plotly_pr(y_true, y_score, title):
    try:
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"AP={ap:.4f}"))
        
        # ДОБАВЛЕНО: showlegend=True принудительно выводит легенду для одной линии
        fig.update_layout(
            title=title, 
            xaxis_title="Recall", 
            yaxis_title="Precision", 
            height=420, 
            showlegend=True
        )
        return fig
    except Exception:
        fig = go.Figure()
        fig.add_annotation(text="PR: error", x=0.5, y=0.5, showarrow=False)
        return fig

def plotly_cm(cm, title):
    z = cm.astype(int)
    x = ["Pred 0\n(legit)", "Pred 1\n(fraud)"]
    y = ["True 0\n(legit)", "True 1\n(fraud)"]
    fig = go.Figure(data=go.Heatmap(z=z, x=x, y=y, colorscale="Blues", text=z, texttemplate="%{text}"))
    fig.update_layout(title=title, height=420)
    return fig

# ---------------- Load dataset ----------------
if upload is None:
    st.info("Загрузите CSV (например, creditcard.csv).")
    st.stop()

try:
    df = load_df(upload)
except Exception as e:
    st.error(f"Ошибка чтения файла: {e}")
    st.stop()

if "Class" not in df.columns:
    st.error("В датасете должна быть колонка 'Class'.")
    st.stop()

st.subheader("Данные — обзор")
st.write(f"Размер: {df.shape}, мошенничеств: {int(df['Class'].sum())} ({df['Class'].sum()/len(df):.4%})")
st.dataframe(df.head(50), height=200)

# ---------------- Central preprocessing UI ----------------
st.markdown("---")
st.subheader("Предобработка (удаление / масштабирование столбцов)")

all_columns = list(df.columns)
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

prev_drop = st.session_state.get("pre_drop_cols", [])
prev_scale = st.session_state.get("pre_scale_cols", [])

col1, col2 = st.columns([1,1])
with col1:
    drop_cols_sel = st.multiselect("Выберите столбцы для УДАЛЕНИЯ", options=all_columns, default=prev_drop, help="Нельзя удалить 'Class' — он будет проигнорирован", key="drop_cols_widget")
with col2:
    scale_cols_sel = st.multiselect("Выберите числовые столбцы для МАСШТАБИРОВАНИЯ", options=numeric_columns, default=prev_scale, key="scale_cols_widget")

apply_col, reset_col = st.columns([1,1])
apply_disabled = False

with apply_col:
    if st.button("Применить предобработку", disabled=apply_disabled, key="apply_preproc"):
        if "Class" in drop_cols_sel:
            st.error("Нельзя удалять 'Class' — отмена операции.")
        else:
            st.session_state["pre_drop_cols"] = drop_cols_sel
            st.session_state["pre_scale_cols"] = scale_cols_sel
            st.session_state["preproc_applied"] = True
            st.success("Выбранная предобработка сохранена и применена.")

with reset_col:
    if st.button("Сбросить предобработку", disabled=apply_disabled, key="reset_preproc"):
        st.session_state.pop("pre_drop_cols", None)
        st.session_state.pop("pre_scale_cols", None)
        st.session_state.pop("preproc_signature", None)
        st.session_state["preproc_applied"] = False
        st.success("Предобработка сброшена.")

# Применяем предобработку только если пользователь нажал кнопку «Применить предобработку»
if st.session_state.get("preproc_applied", False):
    effective_drop = st.session_state.get("pre_drop_cols", [])
    effective_scale = st.session_state.get("pre_scale_cols", [])
else:
    effective_drop = []
    effective_scale = []

X_full = df.copy()
y_full = X_full.pop("Class")

if effective_drop:
    effective_drop = [c for c in effective_drop if c != "Class"]
    X_full = X_full.drop(columns=[c for c in effective_drop if c in X_full.columns], errors='ignore')

if effective_scale:
    scaler = StandardScaler()
    cols_to_scale = [c for c in effective_scale if c in X_full.columns]
    for c in cols_to_scale:
        X_full[c] = safe_to_numeric(X_full[c])
    if cols_to_scale:
        X_full[cols_to_scale] = scaler.fit_transform(X_full[cols_to_scale])

non_num = X_full.select_dtypes(include=['object','category']).columns.tolist()
if non_num:
    st.warning(f"Будут удалены нечисловые поля (после выбранных операций): {non_num}")
    X_full = X_full.drop(columns=non_num, errors='ignore')

# ========== Split (всегда считаем test для визуализаций), но НЕ перезаписываем train_data до применения предобработки ==========
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_full, y_full, test_size=test_size, stratify=y_full, random_state=random_state
)

# Посчитаем какие столбцы были удалены/исключены при предобработке (для информирования пользователя)
# Игнорируем 'Class' при подсчёте удалённых столбцов — её мы всегда выносим в y и не считаем предобработкой
original_cols = [c for c in all_columns if c != "Class"]
removed_columns = [c for c in original_cols if c not in X_full.columns]
removed_cols_msg = (
    f"Удалено столбцов: {len(removed_columns)} ({', '.join(removed_columns)})"
    if removed_columns else "Удалено столбцов: 0"
)

# Показываем сводку ПОСЛЕ применения предобработки — только если пользователь нажал "Применить предобработку"
if st.session_state.get("preproc_applied", False):
    st.write(f"После предобработки — Train: {X_train_full.shape}, Test: {X_test.shape}")
    if removed_columns:
        st.write(removed_cols_msg)
else:
    # Предобработка ещё не применена — показываем подсказку (и не создаём train_data)
    st.info("Предобработка ещё не применена. Выберите столбцы и нажмите «Применить предобработку» для обучения моделей")

# Обновляем сохранённый train_data и подпись предобработки ТОЛЬКО после явного применения предобработки
prev_signature = st.session_state.get("preproc_signature", None)
cur_signature = {"drop": sorted(effective_drop), "scale": sorted(effective_scale)}
if st.session_state.get("preproc_applied", False):
    if st.session_state.get("train_data") is None or prev_signature != cur_signature:
        tdf = X_train_full.copy()
        tdf["Class"] = y_train_full.values
        st.session_state["train_data"] = tdf
        st.session_state["preproc_signature"] = cur_signature
        st.info("train_data обновлена на основе текущей предобработки. Переобучите модели (кнопка в боковой панели).")

# feature_cols — берём из train_data, если он уже создан; иначе пустой список
if st.session_state.get("train_data") is not None:
    feature_cols = list(st.session_state["train_data"].drop(columns=["Class"]).columns)
else:
    feature_cols = []

# ---------------- Training (sequential) ----------------
status = st.empty()
progress = st.progress(0)
models_done = 0
total_models = max(1, len(models_to_run))

if st.session_state.get("streaming", False) and run_button:
    # st.warning("Автопоток включён — остановите его, чтобы запускать обучение вручную.")
    # run_button = False
    # Предупреждаем, но не блокируем: пользователь может запустить ручное обучение параллельно.
    st.warning("Автопоток включён — вы запускаете обучение вручную параллельно с автопотоком. Убедитесь, что это безопасно.")
    # не изменяем run_button — даём пользователю возможность выполнить действие

if run_button:
    # Если train_data ещё не создан (пользователь не применил предобработку) — предупредим и не будем запускать обучение
    if st.session_state.get("train_data") is None:
        st.warning("Примените предобработку перед запуском обучения (нажмите 'Применить предобработку').")
    else:
        if len(models_to_run) == 0:
            st.warning("Выберите модели для обучения.")
        else:
            st.session_state["results"] = {}
            start_all = time.time()
            for idx, name in enumerate(models_to_run, start=1):
                status.info(f"({idx}/{len(models_to_run)}) Обучение: {name} ...")
                progress.progress(int((idx-1)/len(models_to_run)*100))

                train_df = st.session_state["train_data"]
                Xtr_full = train_df.drop(columns=["Class"])
                ytr_full = train_df["Class"]

                if max_train_samples > 0 and len(Xtr_full) > max_train_samples:
                    sample_frac = max_train_samples / len(Xtr_full)
                    Xtr, _, ytr, _ = train_test_split(Xtr_full, ytr_full, train_size=sample_frac, stratify=ytr_full, random_state=random_state)
                else:
                    Xtr, ytr = Xtr_full, ytr_full

                heavy = name in ("SVM", "KNN", "Gradient Boosting", "LightGBM (если установлен)")
                if heavy and use_subsample and 0 < subsample_frac < 1.0:
                    Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=float(subsample_frac), stratify=ytr, random_state=random_state)

                clf = instantiate_model(name)
                if clf is None:
                    st.error(f"Модель {name} недоступна.")
                    continue

                t0 = time.time()
                try:
                    clf.fit(Xtr, ytr)
                except Exception as e:
                    st.error(f"Ошибка обучения {name}: {e}")
                    continue
                fit_time = time.time() - t0

                # ————— Выравниваем колонки теста под те, что использовались при fit — чтобы избежать ошибок feature names —————
                test_X_for_model = X_test.copy()
                if 'Xtr' in locals() and hasattr(Xtr, "columns"):
                    train_cols = list(Xtr.columns)
                    test_X_for_model = test_X_for_model.reindex(columns=train_cols, fill_value=0)

                try:
                    if hasattr(clf, "predict_proba"):
                        y_score = clf.predict_proba(test_X_for_model)[:, 1]
                    else:
                        y_score = clf.decision_function(test_X_for_model)
                        y_score = (y_score - y_score.min()) / max(1e-9, (y_score.max() - y_score.min()))
                except Exception:
                    # fallback to predict (still on aligned test set)
                    y_score = clf.predict(test_X_for_model)

                y_pred = (y_score >= 0.5).astype(int) if isinstance(y_score, np.ndarray) else clf.predict(test_X_for_model)

                metrics = compute_metrics(y_test.values, y_pred, y_score)
                cm = confusion_matrix(y_test.values, y_pred)

                info = {
                    "model_obj": clf,
                    "metrics": metrics,
                    "y_score": y_score,
                    "y_pred": y_pred,
                    "cm": cm,
                    "fit_time": fit_time,
                    "trained_on": len(Xtr),
                    "feature_names": list(Xtr.columns) if hasattr(Xtr, "columns") else []
                }
                st.session_state["results"][name] = info

                # ---> ФИКСИРУЕМ БАЗОВУЮ МОДЕЛЬ ДЛЯ ЧЕСТНОГО ЭКСПЕРИМЕНТА <---
                st.session_state["baseline_models"][name] = copy.deepcopy(clf)
                st.session_state["experiment_history"][name] = {
                    "iteration": [0],
                    "baseline_pr": [metrics["pr_auc"]],
                    "dynamic_pr": [metrics["pr_auc"]]
                }

                ts = datetime.utcnow().isoformat()

                ts = datetime.utcnow().isoformat()
                if name not in st.session_state["history"]:
                    st.session_state["history"][name] = []
                st.session_state["history"][name].append({"timestamp": ts, "metrics": metrics})

                st.subheader(f"Результаты: {name}")
                st.write(f"Время обучения: {fit_time:.1f}s, обучено на {len(Xtr)} образцов")
                st.table(pd.DataFrame([metrics]).T.rename(columns={0: "value"}).style.format("{:.4f}"))

                c1, c2 = st.columns(2)
                key_roc = f"{name}_roc_train_{idx}"
                key_pr = f"{name}_pr_train_{idx}"
                c1.plotly_chart(plotly_roc(y_test.values, y_score, f"ROC — {name}"), use_container_width=True, key=key_roc)
                c2.plotly_chart(plotly_pr(y_test.values, y_score, f"PR — {name}"), use_container_width=True, key=key_pr)

                # Показываем матрицу ошибок (убран лишний дублирующий PR/Score dist)
                c3, _ = st.columns(2)
                key_cm = f"{name}_cm_train_{idx}"
                c3.plotly_chart(plotly_cm(cm, f"Матрица ошибок — {name}"), use_container_width=True, key=key_cm)

                preds_df = pd.DataFrame({"y_true": y_test.values, "y_pred": y_pred, "score": y_score})
                st.download_button(label=f"Скачать предсказания (CSV) — {name}",
                                data=preds_df.to_csv(index=False),
                                file_name=f"preds_{name.replace(' ','_')}.csv",
                                mime="text/csv",
                                key=f"dl_{name}")

                models_done += 1
                progress.progress(int(models_done / total_models * 100))
                time.sleep(0.1)

            status.success("Обучение всех выбранных моделей завершено.")
            st.success(f"Общее время: {time.time() - start_all:.1f}s")

# ---------------- Previously saved results ----------------
st.markdown("---")
st.header("Ранее полученные сохранённые результаты")
if st.session_state["results"]:
    for i, (name, info) in enumerate(st.session_state["results"].items(), start=1):
        st.subheader(f"Модель: {name} (сохранено)")
        m = info["metrics"]
        st.table(pd.DataFrame([m]).T.rename(columns={0: "value"}).style.format("{:.4f}"))
        c1, c2 = st.columns(2)
        key_saved_roc = f"{name}_roc_saved_{i}"
        key_saved_pr = f"{name}_pr_saved_{i}"
        y_true_ref = info.get("y_true", y_test.values)
        c1.plotly_chart(plotly_roc(y_true_ref, info["y_score"], f"ROC — {name}"), use_container_width=True, key=key_saved_roc)
        c2.plotly_chart(plotly_pr(y_true_ref, info["y_score"], f"PR — {name}"), use_container_width=True, key=key_saved_pr)
        c3, c4 = st.columns(2)
        key_saved_cm = f"{name}_cm_saved_{i}"
        c3.plotly_chart(plotly_cm(info.get("cm", confusion_matrix(y_test.values, info["y_pred"])), f"Матрица ошибок — {name}"), use_container_width=True, key=key_saved_cm)
        preds_df = pd.DataFrame({"y_true": y_test.values, "y_pred": info["y_pred"], "score": info["y_score"]})
        st.download_button(label=f"Скачать предсказания (CSV) — {name}",
                           data=preds_df.to_csv(index=False),
                           file_name=f"preds_saved_{name.replace(' ','_')}.csv",
                           mime="text/csv",
                           key=f"dl_saved_{name}")
else:
    st.info("Пока нет сохранённых результатов — обучите модели в боковой панели.")

# ---------------- Self-learning: simulate/upload batches ----------------
st.markdown("---")
st.header("Добавить пакет для самообучения")
sim_frac = st.slider("Доля тестовой выборки для симуляции пакета", 0.01, 0.5, 0.05, 0.01, key="sim_frac")
c1, c2 = st.columns([1,1])

st.markdown("**DB: подключение для потока**")
db_col1, db_col2 = st.columns([3,1])
with db_col1:
    db_url_in = st.text_input("DATABASE_URL (оставьте пустым для sqlite data.db)", value=st.session_state.get("db_url", ""), key="db_url_input")
with db_col2:
    table_select = st.text_input("Таблица для чтения пакетов", value="fraud_stream", key="table_select_input")
chunk_size = st.number_input("Количество строк при чтении", value=1000, step=100, key="chunk_size_input")

if db_url_in != st.session_state.get("db_url", ""):
    st.session_state["db_url"] = db_url_in.strip()

blocked = False

with c1:
    batch_upload = st.file_uploader("Загрузить CSV пакет (с 'Class')", type=["csv"], key="batch_csv_upload")
with c2:
    if st.button("Смоделировать пакет (взять часть теста)", key="simulate_batch", disabled=st.session_state.get("streaming", False)):
        n = int(len(X_test) * float(sim_frac))
        if n < 1:
            st.warning("Доля слишком мала.")
        else:
            sampled = X_test.sample(n=n, random_state=random_state).copy()
            sampled["Class"] = y_test.loc[sampled.index].values
            st.session_state["batches"].append(sampled.reset_index(drop=True))
            st.success(f"Смоделирован пакет: {n} строк, мошенничеств: {int(sampled['Class'].sum())}")

if batch_upload is not None:
    try:
        batch_df = load_df(batch_upload)
        if "Class" not in batch_df.columns:
            st.error("CSV пакет должен содержать колонку 'Class'.")
        else:
            st.session_state["batches"].append(batch_df)
            st.success(f"Загружен пакет: {len(batch_df)} строк")
    except Exception as e:
        st.error(f"Ошибка загрузки: {e}")

# Manual fetch from DB (disabled during streaming)
if st.button("Забрать один пакет из БД", key="manual_fetch_db", disabled=st.session_state.get("streaming", False)):
    try:
        engine = create_engine(st.session_state["db_url"]) if st.session_state["db_url"] else create_engine("sqlite:///data.db")
        try:
            cols = pd.read_sql(f"SELECT * FROM {table_select} LIMIT 0", engine).columns.tolist()
        except Exception:
            cols = []
        if "id" in cols:
            last_id = int(st.session_state.get("last_stream_id", 0))
            q = text(f"SELECT * FROM {table_select} WHERE id > :last_id ORDER BY id ASC LIMIT :chunk")
            df_batch = pd.read_sql(q, engine, params={"last_id": last_id, "chunk": int(chunk_size)})
            if df_batch.shape[0] > 0:
                st.session_state["last_stream_id"] = int(df_batch["id"].max())
        else:
            offset = int(st.session_state.get("last_stream_offset", 0))
            q = text(f"SELECT * FROM {table_select} LIMIT :chunk OFFSET :offset")
            df_batch = pd.read_sql(q, engine, params={"chunk": int(chunk_size), "offset": offset})
            if df_batch.shape[0] > 0:
                st.session_state["last_stream_offset"] = offset + df_batch.shape[0]
        if df_batch is None or df_batch.shape[0] == 0:
            st.warning("В таблице нет новых строк.")
        else:
            st.session_state["batches"].append(df_batch.reset_index(drop=True))
            st.success(f"Забран пакет из БД: {len(df_batch)} строк")
    except Exception as e:
        st.error(f"Ошибка чтения из БД: {e}")

# ====== manual queue (placeholder - single source of truth) ======
st.markdown("")  # small separator

# single placeholder for the queue (we will overwrite it every time)
queue_ph = st.empty()

def render_queue():
    qs = st.session_state.get("batches", [])
    # build markdown text once and overwrite placeholder
    text = f"**В очереди пакетов (ручная очередь): {len(qs)}**\n\n"
    for i, b in enumerate(qs, start=1):
        try:
            frauds = int(b['Class'].sum())
        except Exception:
            frauds = "?"
        text += f"- Пакет #{i}: {len(b)} строк, мошенничеств: {frauds}\n"
    # overwrite previous contents of placeholder
    queue_ph.markdown(text)

# initial render
render_queue()


# ====================================================================================
#     ФУНКЦИЯ 1: РУЧНОЙ РЕЖИМ — САМООБУЧЕНИЕ МОДЕЛЕЙ (ОБНОВЛЕНИЕ СТАТИКИ)
# ====================================================================================
st.markdown("---")
st.header("⚙️ Функция 1: Ручное самообучение статических моделей")

trained = list(st.session_state.get("results", {}).keys())

def _monitor_widget_callback():
    sel = st.session_state.get("monitor_widget", []) or []
    if len(sel) > 3:
        st.session_state["monitor_widget"] = sel[:3]
        st.session_state["monitor_trimmed"] = True
    else:
        st.session_state.pop("monitor_trimmed", None)

if trained:
    st.multiselect(
        "Выбрать модели для мониторинга в ручном режиме (до 3)",
        options=trained,
        key="monitor_widget",
        on_change=_monitor_widget_callback
    )
    sel_safe = st.session_state.get("monitor_widget", []) or []
    if len(sel_safe) > 3:
        sel_safe = sel_safe[:3]
    st.session_state["monitoring"] = sel_safe
else:
    st.info("Нет обученных моделей для мониторинга.")
    st.session_state["monitoring"] = []

# Слайдеры для ручного режима (вынесены наружу, чтобы избежать исчезновения кнопки)
manual_thresholds = {}
if st.session_state.get("monitoring"):
    st.write("Настройка чувствительности генерации предложений:")
    cols_m_sliders = st.columns(len(st.session_state["monitoring"]))
    for idx_ms, m_name in enumerate(st.session_state["monitoring"]):
        with cols_m_sliders[idx_ms]:
            manual_thresholds[m_name] = st.slider(
                f"Порог Δ PR-AUC ({m_name})", 
                0.001, 0.1, 0.01, 0.001, 
                key=f"manual_th_slider_{m_name}"
            )

# Кнопка ручного дообучения статической модели
if st.button("Запустить итерацию самообучения на следующем пакете данных", key="run_manual_iteration", disabled=st.session_state.get("streaming", False)):
    if len(st.session_state.get("monitoring", [])) == 0:
        st.warning("Выберите модели для мониторинга.")
    elif len(st.session_state["batches"]) == 0:
        st.warning("Очередь пакетов пуста. Загрузите или смоделируйте новый пакет.")
    else:
        batch = st.session_state["batches"].pop(0)
        render_queue()   

        st.info(f"Выполняется ручное дообучение статической модели на пакете из {len(batch)} строк.")
        train_df = st.session_state["train_data"]

        feature_cols_local = list(train_df.columns)
        feature_cols_local.remove("Class")
        for c in feature_cols_local:
            if c not in batch.columns:
                batch[c] = 0
        batch_sel = batch[feature_cols_local + ["Class"]]

        # Накапливаем опыт для статической модели
        st.session_state["train_data"] = pd.concat([train_df, batch_sel], ignore_index=True)

        for model_name in st.session_state["monitoring"]:
            st.markdown(f"#### 🔄 Обновление статической модели: {model_name}")
            clf_new = instantiate_model(model_name)
            if clf_new is None: continue

            X_tr_all = st.session_state["train_data"].drop(columns=["Class"])
            y_tr_all = st.session_state["train_data"]["Class"]

            try:
                clf_new.fit(X_tr_all, y_tr_all)
            except Exception as e:
                st.error(f"Ошибка обучения {model_name}: {e}")
                continue

            test_X_aligned = X_test.reindex(columns=list(X_tr_all.columns), fill_value=0)
            try:
                y_score_new = clf_new.predict_proba(test_X_aligned)[:, 1] if hasattr(clf_new, "predict_proba") else clf_new.decision_function(test_X_aligned)
            except:
                y_score_new = clf_new.predict(test_X_aligned)
            y_pred_new = (y_score_new >= 0.5).astype(int) if isinstance(y_score_new, np.ndarray) else clf_new.predict(test_X_aligned)
            metrics_new = compute_metrics(y_test.values, y_pred_new, y_score_new)

            ref_info = st.session_state["deployed"].get(model_name) or st.session_state["results"].get(model_name)
            ref_pr = ref_info["metrics"]["pr_auc"] if ref_info else 0.0
            new_pr = metrics_new["pr_auc"]
            delta = new_pr - ref_pr
            
            st.write(f"PR-AUC — Было: {ref_pr:.4f} | Стало: {new_pr:.4f} | Изменение (Δ): {delta:.4f}")

            delta_needed = manual_thresholds.get(model_name, 0.01)
            if delta >= delta_needed:
                proposal = {
                    "id": f"{model_name}_{int(time.time())}",
                    "model_name": model_name, "clf_new": clf_new,
                    "metrics_new": metrics_new, "y_score_new": y_score_new, "y_pred_new": y_pred_new,
                    "metrics_ref": ref_info["metrics"] if ref_info else None,
                    "y_score_ref": ref_info.get("y_score") if ref_info else None,
                    "y_pred_ref": ref_info.get("y_pred") if ref_info else None,
                    "timestamp": datetime.now().strftime("%d.%m.%Y %H:%M:%S"),
                    "accepted": None, "trigger": "manual"
                }
                st.session_state["proposals"].append(proposal)
                st.success(f"Создано предложение для обновления статической базы {model_name}!")
            else:
                st.info(f"Дообучение выполнено, но прирост качества ниже порога.")


# ====================================================================================
#     ФУНКЦИЯ 2: АВТОНОМНЫЙ РЕЖИМ — ИМИТАЦИЯ ХРОНОЛОГИЧЕСКОГО ПОТОКА (A/B ТЕСТ)
# ====================================================================================
st.markdown("---")
st.header("⏳ Функция 2: Имитация хронологического потока транзакций")

# Вспомогательная функция для прозрачной проверки: обучена ли модель в scikit-learn
def is_model_fitted(model_obj):
    # У всех обученных моделей scikit-learn после fit() появляются свойства, заканчивающиеся на подчёркивание
    return hasattr(model_obj, "classes_") or hasattr(model_obj, "estimators_") or hasattr(model_obj, "coef_")

# Получаем список всех моделей, которые в принципе были обучены через боковую панель
trained_available = list(st.session_state.get("baseline_models", {}).keys())

if trained_available:
    st.multiselect(
        "Выбрать типы моделей для запуска имитации потока данных (до 3)",
        options=trained_available,
        key="stream_monitor_widget"
    )
    st.session_state["stream_monitoring"] = st.session_state.get("stream_monitor_widget", []) or []
else:
    st.info("Нет доступных базовых моделей. Выполните первичное обучение в боковой панели параметров.")
    st.session_state["stream_monitoring"] = []

col_s1, col_s2, col_s3 = st.columns(3)
with col_s1:
    stream_speed = st.number_input("Интервал обновления потока (сек)", min_value=2, value=4, step=1, key="speed_stream_f2")
with col_s2:
    auto_threshold = st.number_input("Авто-обновление при качестве Δ Accuracy >=", min_value=0.001, value=0.002, step=0.001, format="%.3f", key="th_stream_f2")

with col_s3:
    st.write("")
    if not st.session_state.get("streaming", False):
        if st.button("▶ ЗАПУСТИТЬ ИМИТАЦИЮ ПОТОКА", type="primary", use_container_width=True, key="btn_start_f2"):
            if not st.session_state.get("stream_monitoring"):
                st.error("Укажите хотя бы одну модель для запуска имитации потока данных!")
            else:
                st.session_state["stream_static_baselines"] = {}
                st.session_state["stream_dynamic_models"] = {}
                st.session_state["stream_chart_history"] = {}
                
                has_unfitted_error = False
                
                # Фиксируем статическую и динамическую модель в абсолютно ИДЕНТИЧНЫХ условиях
                # Берем оригинальные модели, которые впервые обучились на стартовых данных (из baseline_models)
                for m_name in st.session_state["stream_monitoring"]:
                    initial_baseline_model = st.session_state.get("baseline_models", {}).get(m_name)
                    
                    if initial_baseline_model:
                        # Проверяем прозрачность: если модель пустая, генерируем ошибку и просим переобучить
                        if not is_model_fitted(initial_baseline_model):
                            st.error(f"❌ Критическая ошибка: Базовая модель '{m_name}' не содержит сохраненных весов обучения! Пожалуйста, переобучите её заново в боковой панели.")
                            has_unfitted_error = True
                            continue
                        
                        # Если проверка прошла, клонируем оригинальное состояние для статики и динамики
                        st.session_state["stream_static_baselines"][m_name] = copy.deepcopy(initial_baseline_model)
                        st.session_state["stream_dynamic_models"][m_name] = copy.deepcopy(initial_baseline_model)
                        
                        orig_info = st.session_state["results"].get(m_name)
                        start_accuracy = orig_info["metrics"]["accuracy"] if orig_info else 0.5
                        
                        st.session_state["stream_chart_history"][m_name] = {
                            "step": [0],
                            "static_accuracy": [start_accuracy],
                            "dynamic_accuracy": [start_accuracy]
                        }
                
                if not has_unfitted_error:
                    st.session_state["streaming"] = True
                    st.session_state["stream_iteration"] = 1
                    st.session_state["next_run_at"] = time.time() + stream_speed
                    st.rerun()
    else:
        if st.button("⏹ ОСТАНОВИТЬ ИМИТАЦИЮ ПОТОКА", type="secondary", use_container_width=True, key="btn_stop_f2"):
            st.session_state["streaming"] = False
            st.rerun()

# Логика фоновой обработки циклов автопотока транзакций
if st.session_state.get("streaming", False):
    seconds_left = st.session_state["next_run_at"] - time.time()
    
    timer_placeholder = st.empty()
    if seconds_left > 0:
        timer_placeholder.info(f"⏳ Имитация потока запущена. Поступление следующей порции данных через: {int(seconds_left)+1} сек. (Итерация потока #{st.session_state['stream_iteration']})")
        time.sleep(1)
        st.rerun()
    else:
        timer_placeholder.warning("⚙️ Выполняется параллельный анализ поступающей порции данных...")

        try:
            if len(st.session_state["batches"]) > 0:
                stream_batch = st.session_state["batches"].pop(0)
                render_queue()
            else:
                slice_size = min(1000, len(X_test))
                stream_batch = X_test.sample(n=slice_size, random_state=int(time.time())).copy()
                stream_batch["Class"] = y_test.loc[stream_batch.index].values

            # Очистка входящего пакета от технических метаданных БД
            X_b = stream_batch.drop(columns=["Class"])
            if "created_at" in X_b.columns:
                X_b = X_b.drop(columns=["created_at"])
                
            # Принудительное хронологическое выравнивание признаков
            if st.session_state.get("results"):
                first_m = list(st.session_state["results"].keys())[0]
                expected_features = st.session_state["results"][first_m].get("feature_names", [])
                if expected_features:
                    X_b = X_b.reindex(columns=expected_features, fill_value=0)

            y_b = stream_batch["Class"]

            for m_name in st.session_state.get("stream_monitoring", []):
                # --- 1. ТЕСТ СТАТИЧЕСКОГО ЭТАЛОНА (Замороженная исходная модель) ---
                static_model = st.session_state["stream_static_baselines"].get(m_name)
                acc_static_score = 0.0
                if static_model:
                    try:
                        s_prob = static_model.predict_proba(X_b)[:, 1] if hasattr(static_model, "predict_proba") else static_model.decision_function(X_b)
                    except:
                        s_prob = static_model.predict(X_b)
                    s_pred = (s_prob >= 0.5).astype(int) if isinstance(s_prob, np.ndarray) else static_model.predict(X_b)
                    acc_static_score = compute_metrics(y_b.values, s_pred, s_prob)["accuracy"]

                # --- 2. ТЕСТ ДИНАМИЧЕСКОЙ МОДЕЛИ + АНСАМБЛЬ ЗАСЛУЖЕННЫХ ЭКСПЕРТОВ ---
                dynamic_model = st.session_state["stream_dynamic_models"].get(m_name)
                acc_dynamic_score = 0.0
                
                if dynamic_model:
                    try:
                        d_prob = dynamic_model.predict_proba(X_b)[:, 1] if hasattr(dynamic_model, "predict_proba") else dynamic_model.decision_function(X_b)
                    except:
                        d_prob = dynamic_model.predict(X_b)
                    d_pred = (d_prob >= 0.5).astype(int) if isinstance(d_prob, np.ndarray) else dynamic_model.predict(X_b)
                    
                    # Логическое сложение (Max Pooling) с базой правил долговременной памяти
                    archive_experts = [exp for exp in st.session_state.get("historical_experts", []) if exp["type"] == m_name]
                    if archive_experts:
                        for exp in archive_experts:
                            clf_exp = exp["model_obj"]
                            try:
                                exp_prob = clf_exp.predict_proba(X_b)[:, 1] if hasattr(clf_exp, "predict_proba") else clf_exp.decision_function(X_b)
                            except:
                                exp_prob = clf_exp.predict(X_b)
                            exp_pred = (exp_prob >= 0.5).astype(int) if isinstance(exp_prob, np.ndarray) else clf_exp.predict(X_b)
                            
                            d_pred = np.maximum(d_pred, exp_pred)
                    
                    acc_dynamic_score = compute_metrics(y_b.values, d_pred, d_prob)["accuracy"]

                # Сохраняем шаги для графика
                if m_name not in st.session_state["stream_chart_history"]:
                    st.session_state["stream_chart_history"][m_name] = {"step": [0], "static_accuracy": [acc_static_score], "dynamic_accuracy": [acc_dynamic_score]}
                
                chart_hist = st.session_state["stream_chart_history"][m_name]
                chart_hist["step"].append(len(chart_hist["step"]))
                chart_hist["static_accuracy"].append(acc_static_score)
                chart_hist["dynamic_accuracy"].append(acc_dynamic_score)

                # --- 3. АВТОНОМНОЕ ДООБУЧЕНИЕ ДИНАМИЧЕСКОЙ МОДЕЛИ (Скользящее окно) ---
                current_train = st.session_state["train_data"]
                
                clean_batch = X_b.copy()
                clean_batch["Class"] = y_b.values
                
                updated_train = pd.concat([current_train, clean_batch], ignore_index=True)
                if len(updated_train) > 50000:
                    updated_train = updated_train.iloc[-50000:]
                st.session_state["train_data"] = updated_train

                X_train_stream = st.session_state["train_data"].drop(columns=["Class"])
                y_train_stream = st.session_state["train_data"]["Class"]

                clf_candidate = instantiate_model(m_name)
                if clf_candidate:
                    clf_candidate.fit(X_train_stream, y_train_stream)
                    try:
                        cand_prob = clf_candidate.predict_proba(X_b)[:, 1] if hasattr(clf_candidate, "predict_proba") else clf_candidate.decision_function(X_b)
                    except:
                        cand_prob = clf_candidate.predict(X_b)
                    cand_pred = (cand_prob >= 0.5).astype(int) if isinstance(cand_prob, np.ndarray) else clf_candidate.predict(X_b)
                    cand_acc = compute_metrics(y_b.values, cand_pred, cand_prob)["accuracy"]

                    if (cand_acc - acc_dynamic_score) >= auto_threshold:
                        st.session_state["stream_dynamic_models"][m_name] = clf_candidate

            st.session_state["stream_iteration"] += 1
            st.session_state["next_run_at"] = time.time() + stream_speed
            st.rerun()

        except Exception as str_err:
            st.error(f"Сбой симуляции автопотока: {str_err}")
            st.session_state["streaming"] = False

# Отрисовка графиков сравнения эффективности двух подходов в реальном времени
st.markdown("---")
st.subheader("📊 Результаты эксперимента на динамическом потоке транзакций")

if st.session_state.get("stream_chart_history") and st.session_state.get("stream_monitoring"):
    for m_name in st.session_state["stream_monitoring"]:
        h_data = st.session_state["stream_chart_history"].get(m_name)
        if h_data and len(h_data["step"]) > 1:
            fig_ab = go.Figure()
            fig_ab.add_trace(go.Scatter(
                x=h_data["step"], y=h_data["static_accuracy"],
                mode='lines+markers', name='Замороженная модель (Исходная статика из НИР)',
                line=dict(color='crimson', dash='dash', width=2)
            ))
            fig_ab.add_trace(go.Scatter(
                x=h_data["step"], y=h_data["dynamic_accuracy"],
                mode='lines+markers', name='Адаптивная модель (Динамика + Ансамбль экспертов)',
                line=dict(color='forestgreen', width=4)
            ))
            fig_ab.update_layout(
                title=f"Сравнение изменения метрики Accuracy на потоке данных для {m_name}",
                xaxis_title="Итерация симуляции (Поступающие пакеты)",
                yaxis_title="Accuracy", height=400, hovermode="x unified"
            )
            st.plotly_chart(fig_ab, use_container_width=True)
else:
    st.info("Активируйте симуляцию автопотока для накопления сравнительных данных и построения графиков деградации.")


# ====================================================================================
#         🗄️ УПРАВЛЕНИЕ АРХИВОМ СТАРЫХ УСПЕШНЫХ МОДЕЛЕЙ (АНСАМБЛЬ ЭКСПЕРТОВ)
# ====================================================================================
st.markdown("---")
st.header("🗄️ Управление архивом моделей")

experts_archive = st.session_state.get("historical_experts", [])

if experts_archive:
    type_counts = {}
    for exp in experts_archive:
        type_counts[exp["type"]] = type_counts.get(exp["type"], 0) + 1

    st.write("**Текущий состав долговременной памяти системы:**")
    st.json(type_counts)

    col_del1, col_del2, col_del3 = st.columns([2, 2, 1])
    
    with col_del1:
        del_type = st.selectbox("Алгоритм для очистки", list(type_counts.keys()))
    with col_del2:
        del_count = st.number_input("Удалить N старых моделей", min_value=1, max_value=type_counts.get(del_type, 1), value=1)
    with col_del3:
        st.write("") 
        if st.button("🗑️ Удалить", use_container_width=True):
            indices_of_type = [i for i, exp in enumerate(experts_archive) if exp["type"] == del_type]
            indices_of_type.sort(key=lambda i: experts_archive[i]["timestamp"])
            to_remove = set(indices_of_type[:del_count])
            
            st.session_state["historical_experts"] = [
                exp for i, exp in enumerate(experts_archive) if i not in to_remove
            ]
            st.success(f"Успешно удалено {del_count} старых моделей типа '{del_type}'.")
            st.rerun()
else:
    st.info("Архив пуст. Модели будут добавлены сюда автоматически при принятии предложений об обновлении.")


# ====================================================================================
#               🎯 ВОССТАНОВЛЕННЫЙ БЛОК: ПРЕДЛОЖЕНИЯ ПО ОБНОВЛЕНИЮ МОДЕЛЕЙ
# ====================================================================================
st.markdown("---")
st.header("Предложения по обновлению моделей")

if len(st.session_state.get("proposals", [])) == 0:
    st.info("Нет предложений.")
else:
    for prop in reversed(st.session_state["proposals"]):
        pid = prop["id"]
        name = prop["model_name"]
        st.subheader(f"Предложение: {name} — {prop['timestamp']} (trigger={prop.get('trigger','unknown')})")
        new = prop["metrics_new"]
        ref = prop["metrics_ref"]

        metrics_list = ["accuracy", "pr_auc", "roc_auc", "precision", "recall", "f1"]
        old_vals = []
        new_vals = []
        for m in metrics_list:
            old_val = ref.get(m) if ref is not None and m in ref else np.nan
            new_val = new.get(m) if new is not None and m in new else np.nan
            old_vals.append(old_val)
            new_vals.append(new_val)
        df_comp = pd.DataFrame({"metric": metrics_list, "old": old_vals, "new": new_vals})
        df_comp["old"] = pd.to_numeric(df_comp["old"], errors="coerce")
        df_comp["new"] = pd.to_numeric(df_comp["new"], errors="coerce")
        fmt = {"old": "{:.4f}", "new": "{:.4f}"}
        st.table(df_comp.set_index("metric").style.format(fmt))

        c1, c2 = st.columns(2)
        try:
            fig = go.Figure()
            if prop["y_score_ref"] is not None:
                prec_r, rec_r, _ = precision_recall_curve(y_test.values, prop["y_score_ref"])
                ap_r = average_precision_score(y_test.values, prop["y_score_ref"])
                fig.add_trace(go.Scatter(x=rec_r, y=prec_r, name=f"Старая (AP={ap_r:.4f})"))
            prec_n, rec_n, _ = precision_recall_curve(y_test.values, prop["y_score_new"])
            ap_n = average_precision_score(y_test.values, prop["y_score_new"])
            fig.add_trace(go.Scatter(x=rec_n, y=prec_n, name=f"Новая (AP={ap_n:.4f})"))
            fig.update_layout(title="Precision-Recall: старая vs новая", xaxis_title="Recall", yaxis_title="Precision", height=420)
            c1.plotly_chart(fig, use_container_width=True, key=f"pr_prop_{pid}")
        except Exception as e:
            c1.warning(f"Не удалось построить PR overlap: {e}")

        try:
            fig2 = go.Figure()
            if prop["y_score_ref"] is not None:
                fpr_r, tpr_r, _ = roc_curve(y_test.values, prop["y_score_ref"])
                auc_r = roc_auc_score(y_test.values, prop["y_score_ref"])
                fig2.add_trace(go.Scatter(x=fpr_r, y=tpr_r, name=f"Старая (AUC={auc_r:.4f})"))
            fpr_n, tpr_n, _ = roc_curve(y_test.values, prop["y_score_new"])
            auc_n = roc_auc_score(y_test.values, prop["y_score_new"])
            fig2.add_trace(go.Scatter(x=fpr_n, y=tpr_n, name=f"Новая (AUC={auc_n:.4f})"))
            fig2.update_layout(title="ROC: старая vs новая", xaxis_title="FPR", yaxis_title="TPR", height=420)
            c2.plotly_chart(fig2, use_container_width=True, key=f"roc_prop_{pid}")
        except Exception as e:
            c2.warning(f"Не удалось построить ROC overlap: {e}")

        cm_col1, cm_col2 = st.columns(2)
        if prop["y_pred_ref"] is not None:
            try:
                cm_ref = confusion_matrix(y_test.values, prop["y_pred_ref"])
                cm_col1.plotly_chart(plotly_cm(cm_ref, "Матрица ошибок — старая"), use_container_width=True, key=f"cm_ref_{pid}")
            except Exception:
                cm_col1.info("Старая матрица недоступна.")
        try:
            cm_new = confusion_matrix(y_test.values, prop["y_pred_new"])
            cm_col2.plotly_chart(plotly_cm(cm_new, "Матрица ошибок — новая"), use_container_width=True, key=f"cm_new_{pid}")
        except Exception:
            cm_col2.info("Новая матрица недоступна.")

        if prop.get("accepted", None) is True or pid in st.session_state.get("accepted_props", []):
            st.write("Принято")
            continue

        col_acc, col_rej = st.columns([1,1])
        acc_ph = col_acc.empty()
        rej_ph = col_rej.empty()

        if acc_ph.button(f"Принять обновление ({name})", key=f"accept_{pid}"):
            accepted_list = st.session_state.get("accepted_props", [])
            if pid not in accepted_list:
                st.session_state["accepted_props"] = accepted_list + [pid]
            
            if name in st.session_state["deployed"]:
                old_model_info = st.session_state["deployed"][name]
                expert_record = {
                    "type": name,
                    "model_obj": copy.deepcopy(old_model_info["model_obj"]),
                    "timestamp": old_model_info.get("timestamp", datetime.utcnow().strftime("%d.%m.%Y %H:%M:%S"))
                }
                st.session_state["historical_experts"].append(expert_record)

            st.session_state["deployed"][name] = {
                "model_obj": prop["clf_new"],
                "metrics": prop["metrics_new"],
                "y_score": prop["y_score_new"],
                "y_pred": prop["y_pred_new"],
                "timestamp": prop["timestamp"]
            }
            st.session_state["results"][name] = {
                "model_obj": prop["clf_new"],
                "metrics": prop["metrics_new"],
                "y_score": prop["y_score_new"],
                "y_pred": prop["y_pred_new"],
                "cm": confusion_matrix(y_test.values, prop["y_pred_new"]),
                "fit_time": 0, "trained_on": None, "feature_names": []
            }
            prop["accepted"] = True
            acc_ph.success(f"Модель {name} обновлена (принято).")
            rej_ph.empty()
            st.rerun()

        if rej_ph.button(f"Отклонить ({name})", key=f"reject_{pid}"):
            prop["accepted"] = False
            rej_ph.info("Предложение отклонено.")
            acc_ph.empty()

# ---------------- Deployed models ----------------
st.markdown("---")
st.header("Принятые обновленные модели")
if st.session_state.get("deployed"):
    for name, info in st.session_state["deployed"].items():
        st.write(f"- {name}: accuracy={info['metrics']['accuracy']:.4f}, обновлено: {info['timestamp']}")
else:
    st.info("Нет обновленных моделей.")
