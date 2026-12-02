import os
import time
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score
)
import plotly.graph_objects as go

from sqlalchemy import create_engine, text
from dotenv import load_dotenv

import scipy.stats as stats
import copy  # Нужен для глубокого копирования базовой модели

# Импорт модулей чистой архитектуры проекта
from src.metrics import compute_metrics, get_model_scores, plotly_roc, plotly_pr, plotly_cm, find_optimal_threshold
from src.models import instantiate_model, is_model_fitted

load_dotenv()

st.set_page_config(page_title="Антифрод - self-learning", layout="wide")
st.title("Обнаружение мошенничества")

_HAS_AUTORE = False

# ---------------- Боковая панель параметров ----------------
st.sidebar.header("Параметры")

sample_dataset_path = None
for candidate in [
    os.path.join("data", "creditcard_sample.csv"),
    os.path.join("creditcard_sample.csv"),
    os.path.join("Датасеты", "creditcard_train.csv"),
    os.path.join("creditcard_train.csv"),
]:
    if os.path.exists(candidate):
        sample_dataset_path = candidate
        break

st.sidebar.markdown("**Пример датасета для работы с приложением:**")
if sample_dataset_path and os.path.exists(sample_dataset_path):
    with open(sample_dataset_path, "rb") as f_sample:
        st.sidebar.download_button(
            label="Скачать пример датасета (CSV)",
            data=f_sample.read(),
            file_name=os.path.basename(sample_dataset_path),
            mime="text/csv",
            key="download_sample_dataset_sidebar"
        )

upload = st.sidebar.file_uploader("Загрузить CSV-файл", type=["csv"], key="upload_csv")
test_size = st.sidebar.slider("Доля тестовой выборки", 0.1, 0.5, 0.3, 0.05, key="test_size_sidebar")
random_state = st.sidebar.number_input("Random state", value=42, step=1, key="random_state_sidebar")

st.sidebar.markdown("**Порог отсечки классификации**")
user_threshold_val = st.sidebar.slider(
    "Порог отсечки",
    min_value=0.05,
    max_value=0.50,
    value=0.30,
    step=0.05,
    key="user_th_slider_sidebar",
    help="Транзакции с вероятностью выше порога классифицируются как мошенничество (класс 1). При редком классе мошенничества рекомендуется порог 0.30 для лучшего баланса точности и полноты (Recall)."
)
st.session_state["classification_threshold"] = float(user_threshold_val)

def determine_threshold(y_true, y_score, custom_val=user_threshold_val):
    return float(custom_val)

model_choices = [
    "Logistic Regression",
    "Random Forest",
    "SVM",
    "KNN",
    "Gradient Boosting",
    "Naive Bayes"
]
models_to_run = st.sidebar.multiselect("Выберите модели для обучения", model_choices, default=[], key="models_to_run_sidebar")

st.sidebar.markdown("**Производительность**")
max_train_samples = st.sidebar.number_input("Максимум образцов для обучения (0 = без ограничения)", value=50000, step=1000, key="max_train_samples")
use_subsample = st.sidebar.checkbox("Субсемплирование тяжёлых моделей (SVM/KNN)", value=True, key="use_subsample")
subsample_frac = st.sidebar.slider(
    "Доля выборки для обучения тяжёлых моделей",
    0.10, 0.95, 0.50, 0.05,
    key="subsample_frac",
    disabled=not use_subsample,
    help="Какая часть обучающей выборки останется для обучения тяжёлых алгоритмов (SVM/KNN). Ограничено до 0.95 для обеспечения эффекта ускорения."
)

# блокируем запуск ручного обучения и кнопку закрыть, если автопоток активен
run_button = st.sidebar.button("Обучить и оценить модели последовательно", key="run_models", disabled=st.session_state.get("streaming", False))

if st.sidebar.button("Закрыть приложение", key="close_app"):
    st.session_state["streaming"] = False
    st.session_state["app_closed"] = True

# ---------------- Инициализация переменных сессии ----------------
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
if "fraud_memory_coreset" not in st.session_state:
    st.session_state["fraud_memory_coreset"] = None
if "feature_names" not in st.session_state:
    st.session_state["feature_names"] = []

# Переменные состояния режима имитации потока данных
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

# Начальная инициализация ключа monitor_widget во избежание предупреждений Streamlit
if "monitor_widget" not in st.session_state:
    st.session_state["monitor_widget"] = st.session_state.get("monitoring", [])[:3]

# Хранение идентификаторов принятых предложений для мгновенного скрытия в интерфейсе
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
    st.session_state["stream_interval"] = 4
if "stream_stats" not in st.session_state:
    st.session_state["stream_stats"] = {}
if "stream_finished_banner" not in st.session_state:
    st.session_state["stream_finished_banner"] = None
if "stream_train_buffer" not in st.session_state:
    st.session_state["stream_train_buffer"] = None
# -------------------------------------------

# ==================== Экран завершения работы приложения ====================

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

# ---------------- Вспомогательные функции ----------------
@st.cache_data
def load_df(filelike):
    return pd.read_csv(filelike)

def safe_to_numeric(series):
    return pd.to_numeric(series, errors='coerce').fillna(0)

# Вспомогательные функции метрик и моделей импортированы из пакета src

# ---------------- Загрузка набора данных ----------------
if upload is not None:
    try:
        df = load_df(upload)
    except Exception as e:
        st.error(f"Ошибка чтения файла: {e}")
        st.stop()
elif st.session_state.get("use_sample_df") and sample_dataset_path and os.path.exists(sample_dataset_path):
    try:
        df = pd.read_csv(sample_dataset_path)
        st.info(f"Используется встроенный пример датасета: {os.path.basename(sample_dataset_path)}")
    except Exception as e:
        st.error(f"Ошибка чтения примера датасета: {e}")
        st.stop()
else:
    st.info("Загрузите CSV-файл на боковой панели слева или скачайте готовый пример.")
    if sample_dataset_path and os.path.exists(sample_dataset_path):
        if st.button("Использовать встроенный пример датасета", key="btn_use_sample_dataset"):
            st.session_state["use_sample_df"] = True
            st.rerun()
    st.stop()

if "Class" not in df.columns:
    st.error("В датасете должна быть колонка 'Class'.")
    st.stop()

st.subheader("Данные - обзор")
st.write(f"Размер: {df.shape}, мошенничеств: {int(df['Class'].sum())} ({df['Class'].sum()/len(df):.4%})")
st.dataframe(df.head(50), height=200)

# ---------------- Предобработка признаков (удаление и масштабирование) ----------------
st.markdown("---")
st.subheader("Предобработка (удаление / масштабирование столбцов)")

all_columns = list(df.columns)
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

# Статус предобработки и блокировки:
# 1. Если модели уже обучены (хотя бы один раз), блокируются ВСЕ три кнопки и виджеты
models_already_trained = len(st.session_state.get("baseline_models", {})) > 0 or len(st.session_state.get("results", {})) > 0
preproc_status = st.session_state.get("preproc_status", None)

if models_already_trained:
    btn_apply_disabled = True
    btn_skip_disabled = True
    btn_reset_disabled = True
    widgets_disabled = True
elif preproc_status in ("applied", "skipped"):
    btn_apply_disabled = True
    btn_skip_disabled = True
    btn_reset_disabled = False
    widgets_disabled = True
else:
    btn_apply_disabled = False
    btn_skip_disabled = False
    btn_reset_disabled = True
    widgets_disabled = False

prev_drop = st.session_state.get("pre_drop_cols", [])
prev_scale = st.session_state.get("pre_scale_cols", [])

col1, col2 = st.columns([1, 1])
with col1:
    drop_cols_sel = st.multiselect("Выберите столбцы для УДАЛЕНИЯ", options=all_columns, default=prev_drop, help="Нельзя удалить 'Class' - он будет проигнорирован", key="drop_cols_widget", disabled=widgets_disabled)
with col2:
    scale_cols_sel = st.multiselect("Выберите числовые столбцы для МАСШТАБИРОВАНИЯ", options=numeric_columns, default=prev_scale, key="scale_cols_widget", disabled=widgets_disabled)

c_btn1, c_btn2, c_btn3 = st.columns(3)

with c_btn1:
    if st.button("Применить предобработку", disabled=btn_apply_disabled, key="apply_preproc", use_container_width=True):
        if "Class" in drop_cols_sel:
            st.error("Нельзя удалять целевую колонку 'Class' - отмена операции.")
        else:
            st.session_state["pre_drop_cols"] = drop_cols_sel
            st.session_state["pre_scale_cols"] = scale_cols_sel
            st.session_state["preproc_status"] = "applied"
            st.session_state["preproc_applied"] = True
            st.rerun()

with c_btn2:
    if st.button("Не применять предобработку", disabled=btn_skip_disabled, key="skip_preproc", use_container_width=True):
        st.session_state["pre_drop_cols"] = []
        st.session_state["pre_scale_cols"] = []
        st.session_state["preproc_status"] = "skipped"
        st.session_state["preproc_applied"] = True
        st.rerun()

with c_btn3:
    if st.button("Отменить предобработку", disabled=btn_reset_disabled, key="reset_preproc", use_container_width=True):
        st.session_state.pop("pre_drop_cols", None)
        st.session_state.pop("pre_scale_cols", None)
        st.session_state.pop("preproc_signature", None)
        st.session_state.pop("train_data", None)
        st.session_state.pop("fraud_memory_coreset", None)
        st.session_state["preproc_status"] = None
        st.session_state["preproc_applied"] = False
        st.rerun()

if models_already_trained:
    st.info("🔒 Модели уже обучены. Изменение и отмена предобработки заблокированы во избежание рассинхронизации данных с обученными моделями.")
elif preproc_status == "applied":
    st.success("✅ Предобработка применена (выбранные столбцы удалены / отмасштабированы). Кнопки выбора заблокированы. Для изменения параметров нажмите «Отменить предобработку».")
elif preproc_status == "skipped":
    st.success("✅ Выбран режим без предобработки (исходный датасет без изменений). Кнопки выбора заблокированы. Для изменения параметров нажмите «Отменить предобработку».")
else:
    st.info("ℹ️ Выберите столбцы и нажмите «Применить предобработку» либо нажмите «Не применять предобработку», если хотите использовать исходные данные.")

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

non_num = X_full.select_dtypes(include=['object','category']).columns.tolist()
if non_num:
    st.warning(f"Будут удалены нечисловые поля (после выбранных операций): {non_num}")
    X_full = X_full.drop(columns=non_num, errors='ignore')

# ========== Разбиение выборки на train и test (с фиксацией test для валидации) ==========
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_full, y_full, test_size=test_size, stratify=y_full, random_state=random_state
)

# Сохранение исходного (неотмасштабированного) столбца Amount для финансовой аналитики
if "Amount" in df.columns:
    st.session_state["raw_amount_test"] = df.loc[X_test.index, "Amount"].copy()
else:
    st.session_state["raw_amount_test"] = pd.Series(0.0, index=X_test.index)

# Корректное масштабирование без утечки данных (Data Leakage):
# Скалер обучается (fit) строго на обучающей выборке X_train_full,
# а к тестовой выборке X_test применяется исключительно трансформация (transform).
if effective_scale:
    scaler = StandardScaler()
    cols_to_scale = [c for c in effective_scale if c in X_train_full.columns]
    for c in cols_to_scale:
        X_train_full[c] = safe_to_numeric(X_train_full[c])
        X_test[c] = safe_to_numeric(X_test[c])
    if cols_to_scale:
        X_train_full[cols_to_scale] = scaler.fit_transform(X_train_full[cols_to_scale])
        X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
    st.session_state["scaler"] = scaler
    st.session_state["cols_to_scale"] = cols_to_scale

# Посчитаем какие столбцы были удалены/исключены при предобработке (для информирования пользователя)
# Игнорируем 'Class' при подсчёте удалённых столбцов - её мы всегда выносим в y и не считаем предобработкой
original_cols = [c for c in all_columns if c != "Class"]
removed_columns = [c for c in original_cols if c not in X_full.columns]
removed_cols_msg = (
    f"Удалено столбцов: {len(removed_columns)} ({', '.join(removed_columns)})"
    if removed_columns else "Удалено столбцов: 0"
)

# Показываем сводку ПОСЛЕ применения предобработки - если пользователь сделал выбор
if st.session_state.get("preproc_applied", False):
    tr_rows, tr_cols = X_train_full.shape
    te_rows, te_cols = X_test.shape
    shape_desc = f"Обучающая выборка: {tr_rows:,} строк, {tr_cols} признаков; Тестовая выборка: {te_rows:,} строк, {te_cols} признаков".replace(",", " ")
    if st.session_state.get("preproc_status") == "skipped":
        st.write(f"Режим без предобработки - {shape_desc} (исходные признаки без масштабирования)")
    else:
        st.write(f"После предобработки - {shape_desc}")
        if removed_columns:
            st.write(removed_cols_msg)

# Обновляем сохранённый train_data и подпись предобработки ТОЛЬКО после явного выбора предобработки
prev_signature = st.session_state.get("preproc_signature", None)
cur_signature = {
    "status": st.session_state.get("preproc_status"),
    "drop": sorted(effective_drop),
    "scale": sorted(effective_scale)
}
if st.session_state.get("preproc_applied", False):
    if st.session_state.get("train_data") is None or prev_signature != cur_signature:
        tdf = X_train_full.copy()
        tdf["Class"] = y_train_full.values
        st.session_state["train_data"] = tdf
        st.session_state["feature_names"] = list(X_train_full.columns)
        # Инициализация золотого фонда мошенничества из обучающей выборки
        frauds_init = tdf[tdf["Class"] == 1].copy().reset_index(drop=True)
        st.session_state["fraud_memory_coreset"] = frauds_init
        st.session_state["preproc_signature"] = cur_signature
        if st.session_state.get("preproc_status") == "skipped":
            st.info("Выбран режим без предобработки. Исходный датасет готов к обучению моделей (кнопка в боковой панели параметров).")
        else:
            st.info("Предобработка сохранена. Датасет готов к обучению моделей (кнопка в боковой панели параметров).")

# feature_cols - берём из train_data, если он уже создан; иначе пустой список
if st.session_state.get("train_data") is not None:
    feature_cols = list(st.session_state["train_data"].drop(columns=["Class"]).columns)
else:
    feature_cols = []

# ---------------- Последовательное обучение базовых моделей ----------------
status = st.empty()
progress = st.progress(0)
models_done = 0
total_models = max(1, len(models_to_run))

if st.session_state.get("streaming", False) and run_button:
    # st.warning("Автопоток включён - остановите его, чтобы запускать обучение вручную.")
    # run_button = False
    # Предупреждаем, но не блокируем: пользователь может запустить ручное обучение параллельно.
    st.warning("Автопоток включён - вы запускаете обучение вручную параллельно с автопотоком. Убедитесь, что это безопасно.")
    # не изменяем run_button - даём пользователю возможность выполнить действие

if run_button:
    # Если train_data ещё не создан (пользователь не применил предобработку) - предупредим и не будем запускать обучение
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

                heavy = name in ("SVM", "KNN", "Gradient Boosting")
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

                # Выравнивание колонок теста под признаки обучения во избежание ошибок несовпадения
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
                    # Резервный вызов predict на выровненном тестовом наборе
                    y_score = clf.predict(test_X_for_model)

                cur_th = determine_threshold(y_test.values, y_score)
                y_pred = (y_score >= cur_th).astype(int) if isinstance(y_score, np.ndarray) else clf.predict(test_X_for_model)

                raw_amt_test = st.session_state.get("raw_amount_test", None)
                metrics = compute_metrics(y_test.values, y_pred, y_score, amounts=raw_amt_test)
                metrics["threshold"] = cur_th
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
                if hasattr(Xtr, "columns"):
                    st.session_state["feature_names"] = list(Xtr.columns)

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
                st.write(f"Время обучения: {fit_time:.1f}s, обучено на {len(Xtr)} образцов | Порог отсечки: {cur_th:.2f}")
                st.table(pd.DataFrame([metrics]).T.rename(columns={0: "value"}).style.format("{:.4f}"))

                c1, c2 = st.columns(2)
                key_roc = f"{name}_roc_train_{idx}"
                key_pr = f"{name}_pr_train_{idx}"
                c1.plotly_chart(plotly_roc(y_test.values, y_score, f"ROC - {name}"), use_container_width=True, key=key_roc)
                c2.plotly_chart(plotly_pr(y_test.values, y_score, f"PR - {name}"), use_container_width=True, key=key_pr)

                # Отображение матрицы ошибок классификации
                c3, _ = st.columns(2)
                key_cm = f"{name}_cm_train_{idx}"
                c3.plotly_chart(plotly_cm(cm, f"Матрица ошибок - {name}"), use_container_width=True, key=key_cm)

                preds_df = pd.DataFrame({"y_true": y_test.values, "y_pred": y_pred, "score": y_score})
                st.download_button(label=f"Скачать предсказания (CSV) - {name}",
                                data=preds_df.to_csv(index=False),
                                file_name=f"preds_{name.replace(' ','_')}.csv",
                                mime="text/csv",
                                key=f"dl_{name}")

                models_done += 1
                progress.progress(int(models_done / total_models * 100))
                time.sleep(0.1)

            status.success("Обучение всех выбранных моделей завершено.")
            st.success(f"Общее время: {time.time() - start_all:.1f}s")

# ---------------- Ранее сохраненные результаты ----------------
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
        c1.plotly_chart(plotly_roc(y_true_ref, info["y_score"], f"ROC - {name}"), use_container_width=True, key=key_saved_roc)
        c2.plotly_chart(plotly_pr(y_true_ref, info["y_score"], f"PR - {name}"), use_container_width=True, key=key_saved_pr)
        c3, c4 = st.columns(2)
        key_saved_cm = f"{name}_cm_saved_{i}"
        c3.plotly_chart(plotly_cm(info.get("cm", confusion_matrix(y_test.values, info["y_pred"])), f"Матрица ошибок - {name}"), use_container_width=True, key=key_saved_cm)
        preds_df = pd.DataFrame({"y_true": y_test.values, "y_pred": info["y_pred"], "score": info["y_score"]})
        st.download_button(label=f"Скачать предсказания (CSV) - {name}",
                           data=preds_df.to_csv(index=False),
                           file_name=f"preds_saved_{name.replace(' ','_')}.csv",
                           mime="text/csv",
                           key=f"dl_saved_{name}")
else:
    st.info("Пока нет сохранённых результатов - обучите модели в боковой панели.")

# ---------------- Самообучение: синтетическое моделирование и загрузка пакетов ----------------
def generate_synthetic_batch(base_df, n_samples=1000, fraud_ratio=0.015, noise_level=0.08, random_state=None):
    # Генерация синтетического пакета с добавлением реалистичного шума и дрейфа мошенничества
    rng = np.random.default_rng(random_state)
    if "Class" in base_df.columns:
        legit_src = base_df[base_df["Class"] == 0]
        fraud_src = base_df[base_df["Class"] == 1]
    else:
        legit_src = base_df
        fraud_src = pd.DataFrame()

    n_fraud = max(1, int(n_samples * fraud_ratio))
    n_legit = max(1, n_samples - n_fraud)

    # Легитимные транзакции с добавлением умеренного гауссовского шума
    if len(legit_src) > 0:
        legit_sample = legit_src.sample(n=n_legit, replace=True, random_state=random_state).copy()
        num_cols = [c for c in legit_sample.select_dtypes(include=[np.number]).columns if c != "Class"]
        stds = legit_sample[num_cols].std().replace(0, 1.0)
        noise = rng.normal(0, noise_level, size=(n_legit, len(num_cols))) * stds.values
        legit_sample[num_cols] += noise
        legit_sample["Class"] = 0
    else:
        legit_sample = pd.DataFrame()

    # Мошеннические транзакции с реалистичным дрейфом ключевых паттернов
    if len(fraud_src) > 0:
        fraud_sample = fraud_src.sample(n=n_fraud, replace=True, random_state=random_state).copy()
        num_cols = [c for c in fraud_sample.select_dtypes(include=[np.number]).columns if c != "Class"]
        stds = fraud_sample[num_cols].std().replace(0, 1.0)
        drift = rng.normal(0.08, noise_level * 1.5, size=(n_fraud, len(num_cols))) * stds.values
        fraud_sample[num_cols] += drift
        fraud_sample["Class"] = 1
    elif len(legit_sample) > 0:
        fraud_sample = legit_src.sample(n=n_fraud, replace=True, random_state=random_state).copy()
        num_cols = [c for c in fraud_sample.select_dtypes(include=[np.number]).columns if c != "Class"]
        fraud_sample[num_cols] += rng.normal(2.5, 1.0, size=(n_fraud, len(num_cols)))
        fraud_sample["Class"] = 1
    else:
        fraud_sample = pd.DataFrame()

    res_df = pd.concat([legit_sample, fraud_sample], ignore_index=True)

    # Защита от отрицательных значений для финансовых показателей Amount и времени Time
    if "Amount" in res_df.columns:
        res_df["Amount"] = res_df["Amount"].abs().clip(lower=1.0)
    if "Time" in res_df.columns:
        res_df["Time"] = res_df["Time"].clip(lower=0.0)

    return res_df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

st.markdown("---")
st.header("Добавить пакет для самообучения")
c1, c2 = st.columns([1, 1])

with c1:
    batch_upload = st.file_uploader(
        "Загрузить CSV пакет (необходимо подгружать размеченные данные с колонкой 'Class')",
        type=["csv"],
        key="batch_csv_upload"
    )

with c2:
    st.markdown("**Синтетическое моделирование пакета**")
    synth_col1, synth_col2 = st.columns(2)
    with synth_col1:
        synth_n = st.number_input("Строк в пакете", min_value=100, max_value=10000, value=1000, step=100, key="synth_n_input")
    with synth_col2:
        synth_fraud_pct = st.number_input("Доля фрода (%)", min_value=0.1, max_value=10.0, value=1.0, step=0.1, key="synth_fraud_pct_input")

    if st.button("✨ Сгенерировать синтетический пакет данных", key="simulate_batch", disabled=st.session_state.get("streaming", False)):
        ref_df = None
        if st.session_state.get("train_data") is not None:
            ref_df = st.session_state["train_data"]
        elif 'X_test' in locals() and 'y_test' in locals():
            ref_df = X_test.copy()
            ref_df["Class"] = y_test.values

        if ref_df is None or len(ref_df) == 0:
            st.warning("Перед синтетической генерацией загрузите исходные данные и примените предобработку.")
        else:
            synth_batch = generate_synthetic_batch(
                ref_df,
                n_samples=int(synth_n),
                fraud_ratio=float(synth_fraud_pct) / 100.0,
                random_state=int(np.random.randint(0, 100000))
            )
            st.session_state["batches"].append(synth_batch)
            frauds_cnt = int(synth_batch["Class"].sum())
            st.success(f"Сгенерирован синтетический пакет: {len(synth_batch)} строк, мошенничеств: {frauds_cnt} (дрейф признаков добавлен)")

# Валидация загруженного CSV пакета
if batch_upload is not None:
    file_sig = f"{batch_upload.name}_{batch_upload.size}"
    if st.session_state.get("last_uploaded_batch_sig") != file_sig:
        try:
            batch_df = load_df(batch_upload)
            if len(batch_df) == 0:
                st.error("Ошибка валидации: загруженный CSV файл не содержит строк.")
            elif "Class" not in batch_df.columns:
                st.error("Ошибка валидации: в файле отсутствует колонка 'Class'. Для самообучения и корректной оценки метрик необходимы размеченные данные.")
            else:
                uniq_classes = set(batch_df["Class"].dropna().unique())
                if not uniq_classes.issubset({0, 1, 0.0, 1.0}):
                    st.error(f"Ошибка валидации: колонка 'Class' должна содержать только значения 0 и 1. Обнаружены: {uniq_classes}")
                else:
                    exp_cols = st.session_state.get("feature_names", [])
                    if exp_cols:
                        missing_features = [c for c in exp_cols if c not in batch_df.columns]
                        if missing_features:
                            st.warning(f"Предупреждение: отсутствуют некоторые признаки: {missing_features[:4]} (будут заполнены нулями).")
                    frauds_in_file = int((batch_df["Class"] == 1).sum())
                    st.session_state["batches"].append(batch_df.reset_index(drop=True))
                    st.session_state["last_uploaded_batch_sig"] = file_sig
                    st.success(f"Пакет успешно проверен и добавлен в очередь: {len(batch_df)} строк (мошенничеств: {frauds_in_file})")
        except Exception as e:
            st.error(f"Ошибка загрузки файла: {e}")

st.markdown("**DB: подключение для потока**")
db_col1, db_col2 = st.columns([3, 1])
with db_col1:
    db_url_in = st.text_input("DATABASE_URL (оставьте пустым для sqlite data.db)", value=st.session_state.get("db_url", ""), key="db_url_input")
with db_col2:
    table_select = st.text_input("Таблица для чтения пакетов", value="fraud_stream", key="table_select_input")
chunk_size = st.number_input("Количество строк при чтении", value=1000, step=100, key="chunk_size_input")

if db_url_in != st.session_state.get("db_url", ""):
    st.session_state["db_url"] = db_url_in.strip()

blocked = False

# Ручная загрузка пакета из базы данных (отключена во время потока)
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

# ====== Очередь пакетов данных ======
st.markdown("")  # визуальный разделитель

qs = st.session_state.get("batches", [])
if len(qs) == 0:
    st.info("В очереди самообучения сейчас нет пакетов данных. Добавьте пакеты через загрузку CSV, генерацию или базу данных выше.")
else:
    total_q_rows = sum(len(b) for b in qs)
    total_q_frauds = sum(int(b["Class"].sum()) for b in qs if "Class" in b.columns)
    q_header = f"**В очереди пакетов для самообучения: {len(qs)} (всего строк: {total_q_rows:,}, мошенничеств: {total_q_frauds:,})**\n\n".replace(",", " ")
    for i, b in enumerate(qs, start=1):
        try:
            frauds = int(b['Class'].sum())
        except Exception:
            frauds = "?"
        q_header += f"- Пакет #{i}: {len(b)} строк, мошенничеств: {frauds}\n"
    st.markdown(q_header)

    del_col1, del_col2 = st.columns([2, 1])
    with del_col1:
        batch_to_remove = st.selectbox(
            "Удалить пакет из очереди:",
            options=list(range(1, len(qs) + 1)),
            format_func=lambda idx: f"Пакет #{idx} ({len(qs[idx-1])} строк, мошенничеств: {int(qs[idx-1]['Class'].sum()) if 'Class' in qs[idx-1].columns else '?'})",
            key="select_batch_del"
        )
        if st.button("🗑️ Удалить выбранный пакет", key="btn_del_single_batch", disabled=st.session_state.get("streaming", False)):
            del st.session_state["batches"][batch_to_remove - 1]
            st.session_state["last_uploaded_batch_sig"] = None
            st.success(f"Пакет #{batch_to_remove} удален из очереди.")
            st.rerun()

    with del_col2:
        st.write("")
        st.write("")
        if st.button("🗑️ Очистить всю очередь", key="btn_clear_all_batches", disabled=st.session_state.get("streaming", False)):
            st.session_state["batches"] = []
            st.session_state["last_uploaded_batch_sig"] = None
            st.session_state["last_stream_id"] = 0
            st.session_state["last_stream_offset"] = 0
            st.success("Все пакеты удалены из очереди.")
            st.rerun()


# ====================================================================================
#     ФУНКЦИЯ 1: РУЧНОЙ РЕЖИМ - САМООБУЧЕНИЕ МОДЕЛЕЙ (ОБНОВЛЕНИЕ СТАТИКИ)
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
                0.001, 0.3, 0.01, 0.001, 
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

        st.info(f"Выполняется ручное дообучение статической модели на пакете из {len(batch)} строк.")
        train_df = st.session_state["train_data"]

        feature_cols_local = list(train_df.columns)
        feature_cols_local.remove("Class")
        for c in feature_cols_local:
            if c not in batch.columns:
                batch[c] = 0
        batch_sel = batch[feature_cols_local + ["Class"]]

        # Накапливаем опыт для модели со скользящим окном (до 15 000 строк с сохранением всех мошенничеств)
        updated_train = pd.concat([train_df, batch_sel], ignore_index=True)
        if len(updated_train) > 15000:
            frauds_hist = updated_train[updated_train["Class"] == 1]
            legit_hist = updated_train[updated_train["Class"] == 0]
            legit_keep = max(500, 15000 - len(frauds_hist))
            updated_train = pd.concat([legit_hist.iloc[-legit_keep:], frauds_hist], ignore_index=True)
        st.session_state["train_data"] = updated_train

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
            y_pred_new = (y_score_new >= user_threshold_val).astype(int) if isinstance(y_score_new, np.ndarray) else clf_new.predict(test_X_aligned)
            metrics_new = compute_metrics(y_test.values, y_pred_new, y_score_new)

            ref_info = st.session_state["deployed"].get(model_name) or st.session_state["results"].get(model_name)
            ref_pr = ref_info["metrics"]["pr_auc"] if ref_info else 0.0
            new_pr = metrics_new["pr_auc"]
            delta = new_pr - ref_pr
            
            st.write(f"PR-AUC - Было: {ref_pr:.4f} | Стало: {new_pr:.4f} | Изменение (Δ): {delta:.4f}")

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
                    "accepted": None, "trigger": "Ручное самообучение"
                }
                st.session_state["proposals"].append(proposal)
                st.success(f"Создано предложение для обновления статической базы {model_name}!")
            else:
                st.info(f"Дообучение выполнено, но прирост качества ниже порога.")


# ====================================================================================
#     ФУНКЦИЯ 2: РЕЖИМ ИМИТАЦИИ ПОТОКА ДАННЫХ (СРАВНЕНИЕ СТАТИЧЕСКОЙ И ДИНАМИЧЕСКОЙ МОДЕЛЕЙ)
# ====================================================================================
st.markdown("---")
st.header("⏳ Функция 2: Режим имитации потока данных")

st.markdown(
    """
    В данном режиме выполняется сравнительный эксперимент:
    - **Статическая модель**: неизменная базовая модель, зафиксированная при нажатии кнопки 
      «Обучить и оценить модели последовательно» в боковой панели.
    - **Динамическая модель**: адаптивная модель, которая автоматически дообучается на поступающих 
      пакетах транзакций. Если новая версия превосходит текущую по метрике **PR-AUC**, модель обновляется.
    - **Хронометраж**: фиксируется время инференса (задержка отклика) и время дообучения для объективной оценки вычислительной стоимости.
    """
)

# Список обученных исходных моделей, доступных для эксперимента
trained_available = [m for m, clf in st.session_state.get("baseline_models", {}).items() if is_model_fitted(clf)]

if trained_available:
    st.multiselect(
        "Выберите модели для запуска потока данных (рекомендуется не более 2 моделей):",
        options=trained_available,
        max_selections=2,
        key="stream_monitor_widget",
        help="Ограничение выбора до 2 моделей защищает процессор от перегрузки при непрерывном переобучении."
    )
    st.session_state["stream_monitoring"] = st.session_state.get("stream_monitor_widget", []) or []
else:
    st.warning("Нет доступных базовых моделей. Обучите хотя бы одну модель в боковой панели параметров.")
    st.session_state["stream_monitoring"] = []

col_s1, col_s2, col_s3, col_s4 = st.columns([1.2, 1.2, 1.2, 1.4])
with col_s1:
    stream_speed = st.number_input("Интервал между пакетами (сек)", min_value=5, value=8, max_value=60, step=1, key="speed_stream_f2", help="Минимальный порог 5 сек. Рекомендуется 8-10 сек для стабильного переобучения и наблюдения на среднем ПК.")
with col_s2:
    auto_threshold = st.number_input("Порог авто-обновления по Δ PR-AUC >=", min_value=0.001, value=0.005, step=0.001, format="%.3f", key="th_stream_f2")
with col_s3:
    stream_batch_size = st.number_input("Размер пакета транзакций (строк)", min_value=100, max_value=5000, value=1000, step=100, key="batch_size_f2")

with col_s4:
    st.write("")
    if not st.session_state.get("streaming", False):
        if st.button("▶ ЗАПУСТИТЬ ИМИТАЦИЮ ПОТОКА", type="primary", use_container_width=True, key="btn_start_f2"):
            total_queued_rows = sum(len(b) for b in st.session_state.get("batches", []))
            if not st.session_state.get("stream_monitoring"):
                st.error("Выберите хотя бы одну модель для запуска потока данных.")
            elif total_queued_rows < 15000:
                st.warning(f"В очереди недостаточно данных для запуска потока (сейчас: {total_queued_rows} строк). Подготовьте не менее 15 000 строк транзакций в разделе «Добавить пакет для самообучения» выше (сгенерируйте или загрузите из БД/CSV), после чего запустите поток.")
            else:
                st.session_state["stream_static_baselines"] = {}
                st.session_state["stream_dynamic_models"] = {}
                st.session_state["stream_chart_history"] = {}
                st.session_state["stream_stats"] = {}
                st.session_state["stream_finished_banner"] = None
                st.session_state["stream_train_buffer"] = None

                # Выравнивание тестовой выборки под признаки модели
                for m_name in st.session_state["stream_monitoring"]:
                    base_clf = st.session_state["baseline_models"].get(m_name)
                    if base_clf is None or not is_model_fitted(base_clf):
                        st.error(f"Модель '{m_name}' не содержит обученных весов. Переобучите ее в боковой панели.")
                        continue

                    # Статическая модель - неизменная замороженная копия исходного обучения
                    st.session_state["stream_static_baselines"][m_name] = copy.deepcopy(base_clf)
                    # Динамическая модель - адаптивная копия, стартующая с того же состояния
                    st.session_state["stream_dynamic_models"][m_name] = copy.deepcopy(base_clf)

                    # Начальная оценка на контрольном наборе
                    exp_features = st.session_state.get("results", {}).get(m_name, {}).get("feature_names", [])
                    test_aligned = X_test.copy()
                    if exp_features:
                        test_aligned = test_aligned.reindex(columns=exp_features, fill_value=0)

                    t_start_lat = time.perf_counter()
                    init_score = get_model_scores(base_clf, test_aligned)
                    init_latency_ms = (time.perf_counter() - t_start_lat) * 1000
                    init_pred = (init_score >= user_threshold_val).astype(int)
                    raw_amt_test = st.session_state.get("raw_amount_test", None)
                    init_metrics = compute_metrics(y_test.values, init_pred, init_score, amounts=raw_amt_test)

                    st.session_state["stream_chart_history"][m_name] = {
                        "step": [0],
                        "static_pr_auc": [init_metrics["pr_auc"]],
                        "dynamic_pr_auc": [init_metrics["pr_auc"]],
                        "static_roc_auc": [init_metrics["roc_auc"]],
                        "dynamic_roc_auc": [init_metrics["roc_auc"]],
                        "static_f1": [init_metrics["f1"]],
                        "dynamic_f1": [init_metrics["f1"]],
                        "static_recall": [init_metrics["recall"]],
                        "dynamic_recall": [init_metrics["recall"]],
                        "static_latency_ms": [init_latency_ms],
                        "dynamic_latency_ms": [init_latency_ms],
                        "retrain_time_s": [0.0]
                    }

                    st.session_state["stream_stats"][m_name] = {
                        "total_samples": 0,
                        "total_batches": 0,
                        "total_frauds": 0,
                        "adaptations_count": 0,
                        "last_delta_pr": 0.0,
                        "last_retrain_s": 0.0,
                        "last_static_latency_ms": init_latency_ms,
                        "last_dynamic_latency_ms": init_latency_ms,
                        "current_static_metrics": init_metrics,
                        "current_dynamic_metrics": init_metrics,
                        "last_batch_size": 0,
                        "last_saved_static": 0.0,
                        "last_lost_static": 0.0,
                        "last_saved_dynamic": 0.0,
                        "last_lost_dynamic": 0.0,
                        "cum_saved_static": 0.0,
                        "cum_saved_dynamic": 0.0,
                        "cum_lost_static": 0.0,
                        "cum_lost_dynamic": 0.0
                    }

                st.session_state["streaming"] = True
                st.session_state["stream_iteration"] = 0
                st.session_state["next_run_at"] = time.time()
                st.rerun()
    else:
        if st.button("⏹ ОСТАНОВИТЬ ИМИТАЦИЮ ПОТОКА", type="secondary", use_container_width=True, key="btn_stop_f2"):
            st.session_state["streaming"] = False

            # Генерация официальных предложений по обновлению на основе результатов работы потока
            proposals_generated = 0
            for m_name in st.session_state.get("stream_monitoring", []):
                stat_clf = st.session_state["stream_static_baselines"].get(m_name)
                dyn_clf = st.session_state["stream_dynamic_models"].get(m_name)
                if stat_clf and dyn_clf:
                    exp_features = st.session_state.get("results", {}).get(m_name, {}).get("feature_names", [])
                    test_aligned = X_test.copy()
                    if exp_features:
                        test_aligned = test_aligned.reindex(columns=exp_features, fill_value=0)

                    s_scores = get_model_scores(stat_clf, test_aligned)
                    s_pred = (s_scores >= user_threshold_val).astype(int)
                    s_metrics = compute_metrics(y_test.values, s_pred, s_scores)

                    d_scores = get_model_scores(dyn_clf, test_aligned)
                    d_pred = (d_scores >= user_threshold_val).astype(int)
                    d_metrics = compute_metrics(y_test.values, d_pred, d_scores)

                    stats = st.session_state["stream_stats"].get(m_name, {})
                    iters = st.session_state.get("stream_iteration", 0)
                    adaptations = stats.get("adaptations_count", 0)

                    proposal = {
                        "id": f"{m_name}_stream_{int(time.time())}",
                        "model_name": m_name,
                        "clf_new": copy.deepcopy(dyn_clf),
                        "metrics_new": d_metrics,
                        "y_score_new": d_scores,
                        "y_pred_new": d_pred,
                        "metrics_ref": s_metrics,
                        "y_score_ref": s_scores,
                        "y_pred_ref": s_pred,
                        "timestamp": datetime.now().strftime("%d.%m.%Y %H:%M:%S"),
                        "accepted": None,
                        "trigger": f"Поток (итераций: {iters}, авто-адаптаций: {adaptations})"
                    }
                    st.session_state["proposals"].append(proposal)
                    proposals_generated += 1

            st.session_state["stream_finished_banner"] = (
                f"Имитация потока остановлена. За {st.session_state.get('stream_iteration', 0)} итераций "
                f"сформировано предложений по улучшению: {proposals_generated}. "
                "Ознакомьтесь с ними в блоке «Предложения по обновлению моделей» ниже."
            )
            st.rerun()

# ----------------- ИНФОРМАЦИОННАЯ ПАНЕЛЬ И РЕЗУЛЬТАТЫ ПОТОКА -----------------
st.markdown("---")
st.subheader("📊 Результаты мониторинга потока данных в реальном времени")

if st.session_state.get("stream_finished_banner"):
    st.success(f"✅ {st.session_state['stream_finished_banner']}")

# Строка состояния активности потока
if st.session_state.get("streaming", False):
    seconds_left = max(0, int(st.session_state.get("next_run_at", time.time()) - time.time()) + 1)
    st.info(
        f"⏳ Имитация потока активна. Итерация потока #{st.session_state.get('stream_iteration', 0)} | "
        f"Следующий пакет данных через: {seconds_left} сек."
    )
elif st.session_state.get("stream_iteration", 0) > 0:
    st.info(f"⏹ Поток остановлен. Зафиксированы результаты {st.session_state.get('stream_iteration', 0)} итераций.")
else:
    st.info("Поток не запущен. Выберите модель и нажмите «Запустить имитацию потока».")

# Вывод карточек метрик и сравнения производительности
if st.session_state.get("stream_stats") and st.session_state.get("stream_monitoring"):
    for m_name in st.session_state["stream_monitoring"]:
        stats = st.session_state["stream_stats"].get(m_name)
        if not stats:
            continue

        stat_m = stats["current_static_metrics"]
        dyn_m = stats["current_dynamic_metrics"]
        delta_pr = dyn_m["pr_auc"] - stat_m["pr_auc"]
        delta_f1 = dyn_m["f1"] - stat_m["f1"]

        st.markdown(f"#### 🎯 Модель: {m_name}")
        c_m1, c_m2, c_m3, c_m4, c_m5 = st.columns(5)
        c_m1.metric("PR-AUC (Динамика)", f"{dyn_m['pr_auc']:.4f}", delta=f"{delta_pr:+.4f} к статике")
        c_m2.metric("PR-AUC (Статика)", f"{stat_m['pr_auc']:.4f}")
        c_m3.metric("F1-Score (Динамика)", f"{dyn_m['f1']:.4f}", delta=f"{delta_f1:+.4f}")
        c_m4.metric("Задержка отклика", f"{stats['last_dynamic_latency_ms']:.1f} мс", delta=f"Статика: {stats['last_static_latency_ms']:.1f} мс", delta_color="inverse")
        c_m5.metric("Время переобучения", f"{stats['last_retrain_s']:.2f} с", delta=f"Адаптаций: {stats['adaptations_count']}")

        st.caption(
            f"Обработано транзакций: {stats['total_samples']} | Пакетов: {stats['total_batches']} | "
            f"Мошенничеств в потоке: {stats['total_frauds']} | Успешных замен модели: {stats['adaptations_count']}"
        )

# Графики сравнения метрик и задержек
if st.session_state.get("stream_chart_history") and st.session_state.get("stream_monitoring"):
    for m_name in st.session_state["stream_monitoring"]:
        h_data = st.session_state["stream_chart_history"].get(m_name)
        if h_data and len(h_data["step"]) > 1:
            col_g1, col_g2 = st.columns(2)

            with col_g1:
                fig_pr = go.Figure()
                fig_pr.add_trace(go.Scatter(
                    x=h_data["step"], y=h_data["static_pr_auc"],
                    mode="lines+markers", name="Статическая модель (заморожена)",
                    line=dict(color="crimson", dash="dash", width=2)
                ))
                fig_pr.add_trace(go.Scatter(
                    x=h_data["step"], y=h_data["dynamic_pr_auc"],
                    mode="lines+markers", name="Динамическая модель (адаптивная)",
                    line=dict(color="forestgreen", width=3)
                ))
                fig_pr.update_layout(
                    title=f"График 1: Precision-Recall (PR-AUC) - {m_name}",
                    xaxis_title="Итерация потока",
                    yaxis_title="PR-AUC (Площадь под PR-кривой)",
                    height=380, hovermode="x unified"
                )
                st.plotly_chart(fig_pr, use_container_width=True)

            with col_g2:
                fig_roc = go.Figure()
                roc_s = h_data.get("static_roc_auc", h_data["static_pr_auc"])
                roc_d = h_data.get("dynamic_roc_auc", h_data["dynamic_pr_auc"])
                fig_roc.add_trace(go.Scatter(
                    x=h_data["step"], y=roc_s,
                    mode="lines+markers", name="Статическая модель (заморожена)",
                    line=dict(color="crimson", dash="dash", width=2)
                ))
                fig_roc.add_trace(go.Scatter(
                    x=h_data["step"], y=roc_d,
                    mode="lines+markers", name="Динамическая модель (адаптивная)",
                    line=dict(color="royalblue", width=3)
                ))
                fig_roc.update_layout(
                    title=f"График 2: ROC-AUC - {m_name}",
                    xaxis_title="Итерация потока",
                    yaxis_title="ROC-AUC (Площадь под ROC-кривой)",
                    height=380, hovermode="x unified"
                )
                st.plotly_chart(fig_roc, use_container_width=True)

            col_g3, col_g4 = st.columns(2)

            with col_g3:
                fig_f1 = go.Figure()
                fig_f1.add_trace(go.Scatter(
                    x=h_data["step"], y=h_data["static_f1"],
                    mode="lines+markers", name="F1 (Статическая модель)",
                    line=dict(color="salmon", dash="dash", width=2)
                ))
                fig_f1.add_trace(go.Scatter(
                    x=h_data["step"], y=h_data["dynamic_f1"],
                    mode="lines+markers", name="F1 (Динамическая модель)",
                    line=dict(color="darkorange", width=3)
                ))
                fig_f1.update_layout(
                    title=f"График 3: F1-Score - {m_name}",
                    xaxis_title="Итерация потока",
                    yaxis_title="F1-Score",
                    height=380, hovermode="x unified"
                )
                st.plotly_chart(fig_f1, use_container_width=True)

            with col_g4:
                # Единый наглядный график суммарного времени обработки: Статика vs Динамика
                fig_total_time = go.Figure()
                stat_total_s = [lat / 1000.0 for lat in h_data["static_latency_ms"]]
                dyn_total_s = [
                    (lat / 1000.0) + retrain 
                    for lat, retrain in zip(h_data["dynamic_latency_ms"], h_data["retrain_time_s"])
                ]

                fig_total_time.add_trace(go.Scatter(
                    x=h_data["step"], y=stat_total_s,
                    mode="lines+markers", name="Статика: только инференс (с)",
                    line=dict(color="crimson", dash="dash", width=2),
                    hovertemplate="Итерация %{x}: Статика = %{y:.4f} с (только отклик)<extra></extra>"
                ))
                fig_total_time.add_trace(go.Scatter(
                    x=h_data["step"], y=dyn_total_s,
                    mode="lines+markers", name="Динамика: инференс + дообучение (с)",
                    line=dict(color="darkcyan", width=3),
                    hovertemplate="Итерация %{x}: Динамика = %{y:.4f} с (дообучение + отклик)<extra></extra>"
                ))

                fig_total_time.update_layout(
                    title=f"График 4: Суммарное время обработки - {m_name}",
                    xaxis_title="Итерация потока",
                    yaxis_title="Суммарное время (секунды)",
                    height=380, hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_total_time, use_container_width=True)

            # Итоговая сводная таблица
            if m_name in st.session_state.get("stream_stats", {}):
                cur_s = st.session_state["stream_stats"][m_name]
                sm = cur_s["current_static_metrics"]
                dm = cur_s["current_dynamic_metrics"]
                last_sz = cur_s.get("last_batch_size", 0)
                tot_sz = cur_s.get("total_samples", 0)

                label_saved_batch = f"Предотвращенный ущерб (в последнем пакете: {last_sz:,} тр.)".replace(",", " ")
                label_lost_batch = f"Пропущенные потери / убыток (в последнем пакете: {last_sz:,} тр.)".replace(",", " ")
                label_saved_cum = f"Накопленный предотвращенный ущерб (за весь поток: {tot_sz:,} тр.)".replace(",", " ")
                label_lost_cum = f"Накопленные пропущенные потери (за весь поток: {tot_sz:,} тр.)".replace(",", " ")

                comp_df = pd.DataFrame({
                    "Метрика / Параметр": [
                        "PR-AUC (Основная метрика редкого класса)",
                        "F1-Score (Гармоническое среднее)",
                        "Полнота (Recall - доля пойманного фрода)",
                        "Точность (Precision)",
                        "Accuracy (Общая точность)",
                        label_saved_batch,
                        label_lost_batch,
                        label_saved_cum,
                        label_lost_cum,
                        "Задержка отклика (мс)",
                        "Время адаптации / дообучения (с)"
                    ],
                    "Статическая модель (заморожена)": [
                        f"{sm['pr_auc']:.4f}",
                        f"{sm['f1']:.4f}",
                        f"{sm['recall']:.4f}",
                        f"{sm['precision']:.4f}",
                        f"{sm['accuracy']:.4f}",
                        f"{cur_s.get('last_saved_static', 0.0):,.2f} ₽".replace(",", " "),
                        f"{cur_s.get('last_lost_static', 0.0):,.2f} ₽".replace(",", " "),
                        f"{cur_s.get('cum_saved_static', 0.0):,.2f} ₽".replace(",", " "),
                        f"{cur_s.get('cum_lost_static', 0.0):,.2f} ₽".replace(",", " "),
                        f"{cur_s['last_static_latency_ms']:.2f} мс",
                        "0.00 с (не обучается)"
                    ],
                    "Динамическая модель (адаптивная)": [
                        f"{dm['pr_auc']:.4f}",
                        f"{dm['f1']:.4f}",
                        f"{dm['recall']:.4f}",
                        f"{dm['precision']:.4f}",
                        f"{dm['accuracy']:.4f}",
                        f"{cur_s.get('last_saved_dynamic', 0.0):,.2f} ₽".replace(",", " "),
                        f"{cur_s.get('last_lost_dynamic', 0.0):,.2f} ₽".replace(",", " "),
                        f"{cur_s.get('cum_saved_dynamic', 0.0):,.2f} ₽".replace(",", " "),
                        f"{cur_s.get('cum_lost_dynamic', 0.0):,.2f} ₽".replace(",", " "),
                        f"{cur_s['last_dynamic_latency_ms']:.2f} мс",
                        f"{cur_s['last_retrain_s']:.2f} с"
                    ],
                    "Разница (Динамика - Статика)": [
                        f"{(dm['pr_auc'] - sm['pr_auc']):+.4f}",
                        f"{(dm['f1'] - sm['f1']):+.4f}",
                        f"{(dm['recall'] - sm['recall']):+.4f}",
                        f"{(dm['precision'] - sm['precision']):+.4f}",
                        f"{(dm['accuracy'] - sm['accuracy']):+.4f}",
                        f"{(cur_s.get('last_saved_dynamic', 0.0) - cur_s.get('last_saved_static', 0.0)):+,.2f} ₽".replace(",", " "),
                        f"{(cur_s.get('last_lost_dynamic', 0.0) - cur_s.get('last_lost_static', 0.0)):+,.2f} ₽".replace(",", " "),
                        f"{(cur_s.get('cum_saved_dynamic', 0.0) - cur_s.get('cum_saved_static', 0.0)):+,.2f} ₽".replace(",", " "),
                        f"{(cur_s.get('cum_lost_dynamic', 0.0) - cur_s.get('cum_lost_static', 0.0)):+,.2f} ₽".replace(",", " "),
                        f"{(cur_s['last_dynamic_latency_ms'] - cur_s['last_static_latency_ms']):+.2f} мс",
                        f"+{cur_s['last_retrain_s']:.2f} с"
                    ]
                })
                st.table(comp_df.set_index("Метрика / Параметр"))

# ----------------- ФОНОВЫЙ ШАГ ПОТОКА ДАННЫХ -----------------
if st.session_state.get("streaming", False):
    seconds_left = st.session_state.get("next_run_at", 0) - time.time()

    if seconds_left > 0:
        time.sleep(1)
        st.rerun()
    else:
        try:
            # Извлечение очередного пакета транзакций строго заданного размера
            if len(st.session_state.get("batches", [])) > 0:
                first_b = st.session_state["batches"][0]
                req_size = int(stream_batch_size)
                if len(first_b) <= req_size:
                    stream_batch = st.session_state["batches"].pop(0)
                else:
                    stream_batch = first_b.iloc[:req_size].copy().reset_index(drop=True)
                    st.session_state["batches"][0] = first_b.iloc[req_size:].copy().reset_index(drop=True)
            else:
                # Все пакеты из очереди обработаны: автоматически завершаем имитацию потока
                st.session_state["streaming"] = False
                
                # Формируем итоговые предложения по улучшению
                proposals_generated = 0
                for m_name in st.session_state.get("stream_monitoring", []):
                    stat_clf = st.session_state["stream_static_baselines"].get(m_name)
                    dyn_clf = st.session_state["stream_dynamic_models"].get(m_name)
                    if stat_clf and dyn_clf:
                        exp_features = st.session_state.get("feature_names", []) or st.session_state.get("results", {}).get(m_name, {}).get("feature_names", [])
                        test_aligned = X_test.copy()
                        if exp_features:
                            test_aligned = test_aligned.reindex(columns=exp_features, fill_value=0)

                        s_scores = get_model_scores(stat_clf, test_aligned)
                        s_pred = (s_scores >= user_threshold_val).astype(int)
                        s_metrics = compute_metrics(y_test.values, s_pred, s_scores)

                        d_scores = get_model_scores(dyn_clf, test_aligned)
                        d_pred = (d_scores >= user_threshold_val).astype(int)
                        d_metrics = compute_metrics(y_test.values, d_pred, d_scores)

                        stats = st.session_state["stream_stats"].get(m_name, {})
                        iters = st.session_state.get("stream_iteration", 0)
                        adaptations = stats.get("adaptations_count", 0)

                        proposal = {
                            "id": f"{m_name}_stream_{int(time.time())}",
                            "model_name": m_name,
                            "clf_new": copy.deepcopy(dyn_clf),
                            "metrics_new": d_metrics,
                            "y_score_new": d_scores,
                            "y_pred_new": d_pred,
                            "metrics_ref": s_metrics,
                            "y_score_ref": s_scores,
                            "y_pred_ref": s_pred,
                            "timestamp": datetime.now().strftime("%d.%m.%Y %H:%M:%S"),
                            "accepted": None,
                            "trigger": f"Поток завершен (пакетов: {iters}, адаптаций: {adaptations})"
                        }
                        st.session_state["proposals"].append(proposal)
                        proposals_generated += 1

                st.session_state["stream_finished_banner"] = (
                    f"Все подготовленные пакеты данных успешно обработаны! Имитация потока завершена. "
                    f"Сформировано предложений по улучшению: {proposals_generated}. "
                    "Ознакомьтесь с результатами в блоке «Предложения по обновлению моделей» ниже."
                )
                st.rerun()

            # Очистка входящего пакета от технических метаданных
            y_b = stream_batch["Class"]
            X_b = stream_batch.drop(columns=["Class", "id", "created_at", "Unnamed: 0"], errors="ignore")

            # Надежное определение списка признаков модели для любого датасета
            expected_features = st.session_state.get("feature_names", [])
            if not expected_features and st.session_state.get("train_data") is not None:
                expected_features = list(st.session_state["train_data"].drop(columns=["Class"], errors="ignore").columns)
            if not expected_features and st.session_state.get("baseline_models"):
                for b_clf in st.session_state["baseline_models"].values():
                    if hasattr(b_clf, "feature_names_in_"):
                        expected_features = list(b_clf.feature_names_in_)
                        break
            if not expected_features and 'X_test' in locals() and hasattr(X_test, "columns"):
                expected_features = [c for c in X_test.columns if c != "Class"]

            if expected_features:
                X_b = X_b.reindex(columns=expected_features, fill_value=0)

            # Формирование оценочного окна: объединение текущего пакета со стратифицированным контрольным срезом теста
            ctrl_slice = min(400, len(X_test))
            frauds_idx = y_test[y_test == 1].index
            legit_idx = y_test[y_test == 0].index
            n_fraud_ctrl = min(15, len(frauds_idx))
            n_legit_ctrl = min(ctrl_slice - n_fraud_ctrl, len(legit_idx))
            if n_fraud_ctrl > 0:
                s_fraud = frauds_idx.to_series().sample(n=n_fraud_ctrl, random_state=42)
                s_legit = legit_idx.to_series().sample(n=n_legit_ctrl, random_state=42)
                sample_idx = pd.concat([s_fraud, s_legit]).index
            else:
                sample_idx = X_test.sample(n=ctrl_slice, random_state=42).index
            ctrl_X = X_test.loc[sample_idx].copy()
            if expected_features:
                ctrl_X = ctrl_X.reindex(columns=expected_features, fill_value=0)
            ctrl_y = y_test.loc[sample_idx]

            # Извлечение исходных (неотмасштабированных) сумм Amount для финансового анализа
            raw_amt_b = stream_batch["Amount"].values if "Amount" in stream_batch.columns else np.zeros(len(stream_batch))
            raw_amt_test = st.session_state.get("raw_amount_test", None)
            raw_amt_ctrl = raw_amt_test.loc[sample_idx].values if raw_amt_test is not None else np.zeros(len(sample_idx))
            amounts_eval = np.concatenate([raw_amt_b, raw_amt_ctrl])

            # Масштабирование признаков для входа моделей (если скалер был применен в предобработке)
            scaler = st.session_state.get("scaler")
            cols_to_scale = st.session_state.get("cols_to_scale", [])
            X_b_scaled = X_b.copy()
            if scaler and cols_to_scale:
                s_cols = [c for c in cols_to_scale if c in X_b_scaled.columns]
                if s_cols:
                    X_b_scaled[s_cols] = scaler.transform(X_b_scaled[s_cols])

            X_eval = pd.concat([X_b_scaled, ctrl_X], ignore_index=True)
            y_eval = pd.concat([y_b, ctrl_y], ignore_index=True)

            # Накопление «Золотого фонда мошенничества» (Experience Replay Coreset)
            new_frauds = stream_batch[stream_batch["Class"] == 1].copy()
            if len(new_frauds) > 0:
                if expected_features:
                    new_frauds_aligned = new_frauds.reindex(columns=expected_features + ["Class"], fill_value=0)
                else:
                    new_frauds_aligned = new_frauds.drop(columns=["id", "created_at", "Unnamed: 0"], errors="ignore")
                if st.session_state.get("fraud_memory_coreset") is None:
                    st.session_state["fraud_memory_coreset"] = new_frauds_aligned.reset_index(drop=True)
                else:
                    st.session_state["fraud_memory_coreset"] = pd.concat(
                        [st.session_state["fraud_memory_coreset"], new_frauds_aligned],
                        ignore_index=True
                    ).drop_duplicates().reset_index(drop=True)

            # Накопление обучающего буфера динамической модели
            clean_batch = X_b.copy()
            clean_batch["Class"] = y_b.values

            if st.session_state.get("stream_train_buffer") is None:
                st.session_state["stream_train_buffer"] = clean_batch
            else:
                st.session_state["stream_train_buffer"] = pd.concat(
                    [st.session_state["stream_train_buffer"], clean_batch], ignore_index=True
                )

            # Ограничение размера скользящего обучающего окна до 4000 образцов с сохранением всех мошенничеств
            full_buffer = st.session_state["stream_train_buffer"]
            if len(full_buffer) > 4000:
                frauds_in_buf = full_buffer[full_buffer["Class"] == 1]
                legit_in_buf = full_buffer[full_buffer["Class"] == 0]
                legit_keep = max(100, 4000 - len(frauds_in_buf))
                sampled_legit = legit_in_buf.iloc[-legit_keep:]
                st.session_state["stream_train_buffer"] = pd.concat([sampled_legit, frauds_in_buf], ignore_index=True)

            # Подмешивание «Золотого фонда мошенничества» перед переобучением динамической модели
            train_win = st.session_state["stream_train_buffer"]
            if st.session_state.get("fraud_memory_coreset") is not None and len(st.session_state["fraud_memory_coreset"]) > 0:
                coreset = st.session_state["fraud_memory_coreset"]
                if expected_features:
                    coreset = coreset.reindex(columns=expected_features + ["Class"], fill_value=0)
                train_win = pd.concat([train_win, coreset], ignore_index=True).drop_duplicates().reset_index(drop=True)

            X_tr_win = train_win.drop(columns=["Class"])
            y_tr_win = train_win["Class"]

            # Обработка каждой модели
            for m_name in st.session_state.get("stream_monitoring", []):
                static_model = st.session_state["stream_static_baselines"].get(m_name)
                dynamic_model = st.session_state["stream_dynamic_models"].get(m_name)
                if not static_model or not dynamic_model:
                    continue

                # 1. Замер времени инференса и метрик статической модели
                t_s_start = time.perf_counter()
                s_scores = get_model_scores(static_model, X_eval)
                s_lat_ms = (time.perf_counter() - t_s_start) * 1000
                s_pred = (s_scores >= user_threshold_val).astype(int)
                s_metrics = compute_metrics(y_eval.values, s_pred, s_scores, amounts=amounts_eval)

                # 2. Замер времени инференса и метрик текущей динамической модели
                t_d_start = time.perf_counter()
                d_scores = get_model_scores(dynamic_model, X_eval)
                d_lat_ms = (time.perf_counter() - t_d_start) * 1000
                d_pred = (d_scores >= user_threshold_val).astype(int)
                d_metrics = compute_metrics(y_eval.values, d_pred, d_scores, amounts=amounts_eval)

                # 3. Дообучение модели-кандидата на окне потока и Золотом фонде

                t_fit_start = time.perf_counter()
                candidate_model = instantiate_model(m_name)
                if candidate_model is not None and len(np.unique(y_tr_win)) > 1:
                    try:
                        candidate_model.fit(X_tr_win, y_tr_win)
                        retrain_s = time.perf_counter() - t_fit_start

                        cand_scores = get_model_scores(candidate_model, X_eval)
                        cand_pred = (cand_scores >= user_threshold_val).astype(int)
                        cand_metrics = compute_metrics(y_eval.values, cand_pred, cand_scores, amounts=amounts_eval)

                        # Сравнение по метрике PR-AUC (Average Precision)
                        delta_pr = cand_metrics["pr_auc"] - d_metrics["pr_auc"]
                        if delta_pr >= auto_threshold:
                            st.session_state["stream_dynamic_models"][m_name] = candidate_model
                            d_metrics = cand_metrics
                            d_lat_ms = (time.perf_counter() - t_fit_start - retrain_s) * 1000
                            st.session_state["stream_stats"][m_name]["adaptations_count"] += 1
                    except Exception as train_exc:
                        retrain_s = 0.0
                else:
                    retrain_s = 0.0

                # 4. Обновление истории графиков
                if m_name in st.session_state["stream_chart_history"]:
                    ch = st.session_state["stream_chart_history"][m_name]
                    ch["step"].append(len(ch["step"]))
                    ch["static_pr_auc"].append(s_metrics["pr_auc"])
                    ch["dynamic_pr_auc"].append(d_metrics["pr_auc"])
                    ch["static_roc_auc"].append(s_metrics["roc_auc"])
                    ch["dynamic_roc_auc"].append(d_metrics["roc_auc"])
                    ch["static_f1"].append(s_metrics["f1"])
                    ch["dynamic_f1"].append(d_metrics["f1"])
                    ch["static_recall"].append(s_metrics["recall"])
                    ch["dynamic_recall"].append(d_metrics["recall"])
                    ch["static_latency_ms"].append(s_lat_ms)
                    ch["dynamic_latency_ms"].append(d_lat_ms)
                    ch["retrain_time_s"].append(retrain_s)

                # 5. Обновление статистики
                if m_name in st.session_state["stream_stats"]:
                    st_entry = st.session_state["stream_stats"][m_name]
                    st_entry["total_samples"] += len(stream_batch)
                    st_entry["total_batches"] += 1
                    st_entry["total_frauds"] += int(y_b.sum())
                    st_entry["last_delta_pr"] = d_metrics["pr_auc"] - s_metrics["pr_auc"]
                    st_entry["last_retrain_s"] = retrain_s
                    st_entry["last_static_latency_ms"] = s_lat_ms
                    st_entry["last_dynamic_latency_ms"] = d_lat_ms
                    st_entry["current_static_metrics"] = s_metrics
                    st_entry["current_dynamic_metrics"] = d_metrics

                    # Накопительный подсчет предотвращенных и упущенных средств по входящему пакету потока
                    batch_amt = raw_amt_b
                    batch_fraud = (y_b.values == 1)
                    s_b_pred = s_pred[:len(stream_batch)]
                    d_b_pred = d_pred[:len(stream_batch)]

                    b_saved_s = float(np.sum(batch_amt[batch_fraud & (s_b_pred == 1)]))
                    b_lost_s = float(np.sum(batch_amt[batch_fraud & (s_b_pred == 0)]))
                    b_saved_d = float(np.sum(batch_amt[batch_fraud & (d_b_pred == 1)]))
                    b_lost_d = float(np.sum(batch_amt[batch_fraud & (d_b_pred == 0)]))

                    st_entry["last_batch_size"] = len(stream_batch)
                    st_entry["last_saved_static"] = b_saved_s
                    st_entry["last_lost_static"] = b_lost_s
                    st_entry["last_saved_dynamic"] = b_saved_d
                    st_entry["last_lost_dynamic"] = b_lost_d

                    st_entry["cum_saved_static"] = st_entry.get("cum_saved_static", 0.0) + b_saved_s
                    st_entry["cum_lost_static"] = st_entry.get("cum_lost_static", 0.0) + b_lost_s
                    st_entry["cum_saved_dynamic"] = st_entry.get("cum_saved_dynamic", 0.0) + b_saved_d
                    st_entry["cum_lost_dynamic"] = st_entry.get("cum_lost_dynamic", 0.0) + b_lost_d

            st.session_state["stream_iteration"] += 1
            st.session_state["next_run_at"] = time.time() + stream_speed
            st.rerun()

        except Exception as stream_err:
            st.error(f"Сбой в цикле потока: {stream_err}")
            st.session_state["streaming"] = False

# ====================================================================================
#         🗄️ УПРАВЛЕНИЕ АРХИВОМ СТАРЫХ УСПЕШНЫХ МОДЕЛЕЙ (АНСАМБЛЬ ЭКСПЕРТОВ)
# ====================================================================================
st.markdown("---")
st.header("🗄️ Управление архивом моделей")

experts_archive = st.session_state.get("historical_experts", [])

if experts_archive:
    st.write(f"**В долговременной памяти сохранено версий моделей: {len(experts_archive)}**")
    
    archive_rows = []
    for idx, exp in enumerate(reversed(experts_archive), start=1):
        m = exp.get("metrics") or {}
        pr_val = f"{m.get('pr_auc', 0.0):.4f}" if m else " - "
        f1_val = f"{m.get('f1', 0.0):.4f}" if m else " - "
        acc_val = f"{m.get('accuracy', 0.0):.4f}" if m else " - "
        archive_rows.append({
            "№": idx,
            "Алгоритм": exp["type"],
            "Дата архивации": exp.get("timestamp", " - "),
            "PR-AUC": pr_val,
            "F1-Score": f1_val,
            "Accuracy": acc_val,
            "Примечание": exp.get("version_note", "Предыдущая версия модели")
        })
    
    st.dataframe(pd.DataFrame(archive_rows).set_index("№"), use_container_width=True)

    col_del1, col_del2, col_del3 = st.columns([2, 2, 1])
    with col_del1:
        type_counts = {}
        for exp in experts_archive:
            type_counts[exp["type"]] = type_counts.get(exp["type"], 0) + 1
        del_type = st.selectbox("Алгоритм для очистки", list(type_counts.keys()))
    with col_del2:
        del_count = st.number_input("Удалить N старых версий", min_value=1, max_value=type_counts.get(del_type, 1), value=1)
    with col_del3:
        st.write("") 
        if st.button("🗑️ Удалить", use_container_width=True):
            indices_of_type = [i for i, exp in enumerate(experts_archive) if exp["type"] == del_type]
            indices_of_type.sort(key=lambda i: experts_archive[i].get("timestamp", ""))
            to_remove = set(indices_of_type[:del_count])
            
            st.session_state["historical_experts"] = [
                exp for i, exp in enumerate(experts_archive) if i not in to_remove
            ]
            st.success(f"Удалено {del_count} архивных версий алгоритма '{del_type}'.")
            st.rerun()
else:
    st.info("Архив пуст. При нажатии кнопки «Принять обновление» в блоке предложений ниже, старая версия модели автоматически сохранится сюда для истории и возможности отката.")


# ====================================================================================
#               🎯 ВОССТАНОВЛЕННЫЙ БЛОК: ПРЕДЛОЖЕНИЯ ПО ОБНОВЛЕНИЮ МОДЕЛЕЙ
# ====================================================================================
st.markdown("---")
st.header("Предложения по обновлению моделей")

if st.session_state.get("proposal_action_msg"):
    st.success(st.session_state.pop("proposal_action_msg"))

if len(st.session_state.get("proposals", [])) == 0:
    st.info("Нет предложений.")
else:
    for prop in reversed(st.session_state["proposals"]):
        pid = prop["id"]
        name = prop["model_name"]
        raw_trig = str(prop.get("trigger", "автопоток"))
        trig_display = "Ручное самообучение" if "manual" in raw_trig.lower() else raw_trig
        st.subheader(f"Предложение: {name} - {prop['timestamp']} (источник: {trig_display})")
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
                cm_col1.plotly_chart(plotly_cm(cm_ref, "Матрица ошибок - старая"), use_container_width=True, key=f"cm_ref_{pid}")
            except Exception:
                cm_col1.info("Старая матрица недоступна.")
        try:
            cm_new = confusion_matrix(y_test.values, prop["y_pred_new"])
            cm_col2.plotly_chart(plotly_cm(cm_new, "Матрица ошибок - новая"), use_container_width=True, key=f"cm_new_{pid}")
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
            
            # Надежное сохранение предыдущей активной модели в долговременный архив
            old_model_info = None
            if name in st.session_state.get("deployed", {}):
                old_model_info = st.session_state["deployed"][name]
            elif name in st.session_state.get("results", {}):
                old_model_info = st.session_state["results"][name]
            elif name in st.session_state.get("baseline_models", {}):
                old_model_info = {
                    "model_obj": st.session_state["baseline_models"][name],
                    "metrics": prop.get("metrics_ref", {}),
                    "timestamp": "Исходное обучение"
                }

            if old_model_info and "model_obj" in old_model_info:
                expert_record = {
                    "type": name,
                    "model_obj": copy.deepcopy(old_model_info["model_obj"]),
                    "metrics": old_model_info.get("metrics", prop.get("metrics_ref", {})),
                    "timestamp": old_model_info.get("timestamp", datetime.now().strftime("%d.%m.%Y %H:%M:%S")),
                    "version_note": f"Заменена на новую версию при принятии предложения {pid}"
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
                "fit_time": 0, "trained_on": None, "feature_names": list(st.session_state.get("feature_names", []))
            }
            # Удаляем принятое предложение из списка предложений, чтобы не засорять раздел
            st.session_state["proposals"] = [p for p in st.session_state.get("proposals", []) if p["id"] != pid]
            st.session_state["proposal_action_msg"] = f"Модель '{name}' успешно принята и развернута! Предыдущая версия сохранена в архив моделей."
            st.rerun()

        if rej_ph.button(f"Отклонить ({name})", key=f"reject_{pid}"):
            # Удаляем отклоненное предложение из списка
            st.session_state["proposals"] = [p for p in st.session_state.get("proposals", []) if p["id"] != pid]
            st.session_state["proposal_action_msg"] = f"Предложение по обновлению для '{name}' отклонено и удалено из списка."
            st.rerun()

# ---------------- Развернутые обновленные модели ----------------
st.markdown("---")
st.header("Принятые обновленные модели")
if st.session_state.get("deployed"):
    for name, info in st.session_state["deployed"].items():
        st.write(f"- {name}: accuracy={info['metrics']['accuracy']:.4f}, обновлено: {info['timestamp']}")
else:
    st.info("Нет обновленных моделей.")
