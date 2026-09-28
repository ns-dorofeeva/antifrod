# src/metrics.py
"""
Модуль расчета метрик качества моделей и интерактивной визуализации Plotly.
"""

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score
)


def compute_metrics(y_true, y_pred, y_score, amounts=None):
    # Расчет метрик бинарной классификации для несбалансированных данных
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        if len(np.unique(y_true)) > 1:
            roc_auc = roc_auc_score(y_true, y_score)
        else:
            roc_auc = float("nan")
    except Exception:
        roc_auc = float("nan")
    try:
        if int(np.sum(np.asarray(y_true) == 1)) > 0:
            pr_auc = average_precision_score(y_true, y_score)
        else:
            pr_auc = float("nan")
    except Exception:
        pr_auc = float("nan")

    saved_amount = 0.0
    lost_amount = 0.0
    total_fraud_amount = 0.0
    if amounts is not None:
        try:
            amt_arr = np.asarray(amounts).ravel()
            y_t_arr = np.asarray(y_true).ravel()
            y_p_arr = np.asarray(y_pred).ravel()
            fraud_mask = (y_t_arr == 1)
            total_fraud_amount = float(np.sum(amt_arr[fraud_mask]))
            # Предотвращенный ущерб: мошенничество обнаружено и заблокировано
            saved_amount = float(np.sum(amt_arr[fraud_mask & (y_p_arr == 1)]))
            # Пропущенный ущерб: мошенничество не распознано (прямой убыток)
            lost_amount = float(np.sum(amt_arr[fraud_mask & (y_p_arr == 0)]))
        except Exception:
            pass

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "saved_amount": saved_amount,
        "lost_amount": lost_amount,
        "total_fraud_amount": total_fraud_amount
    }


def find_optimal_threshold(y_true, y_score):
    # Поиск порога классификации, максимизирующего метрику F1-Score при редком классе
    try:
        prec, rec, thresholds = precision_recall_curve(y_true, y_score)
        f1_arr = 2 * (prec * rec) / np.maximum(1e-9, (prec + rec))
        if len(thresholds) > 0 and len(f1_arr) > 0:
            best_idx = int(np.nanargmax(f1_arr))
            if best_idx < len(thresholds):
                return float(thresholds[best_idx]), float(f1_arr[best_idx])
    except Exception:
        pass
    return 0.5, 0.0


def get_model_scores(clf, X):
    # Извлечение непрерывных оценок вероятности положительного класса
    # Защита от несовпадения признаков (например, наличие Time или несоответствие колонок)
    if hasattr(X, "columns") and hasattr(clf, "feature_names_in_"):
        expected_cols = list(clf.feature_names_in_)
        if list(X.columns) != expected_cols:
            X = X.reindex(columns=expected_cols, fill_value=0)

    try:
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(X)[:, 1]
        elif hasattr(clf, "decision_function"):
            score = clf.decision_function(X)
            denom = max(1e-9, float(score.max() - score.min()))
            return (score - score.min()) / denom
    except Exception:
        pass
    pred = clf.predict(X)
    return np.asarray(pred, dtype=float)


def plotly_roc(y_true, y_score, title):
    # Построение ROC-кривой с расчетом площади под кривой (ROC-AUC)
    try:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC={auc:.4f}"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), showlegend=False))
        fig.update_layout(title=title, xaxis_title="FPR", yaxis_title="TPR", height=420)
        return fig
    except Exception:
        fig = go.Figure()
        fig.add_annotation(text="ROC: ошибка построения", x=0.5, y=0.5, showarrow=False)
        return fig


def plotly_pr(y_true, y_score, title):
    # Построение Precision-Recall кривой с расчетом PR-AUC (Average Precision)
    try:
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"AP={ap:.4f}"))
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
        fig.add_annotation(text="PR: ошибка построения", x=0.5, y=0.5, showarrow=False)
        return fig


def plotly_cm(cm, title):
    # Тепловая карта матрицы ошибок классификации с обозначениями TP, TN, FP, FN
    z = np.asarray(cm, dtype=int)
    if z.shape != (2, 2):
        full_cm = np.zeros((2, 2), dtype=int)
        full_cm[:z.shape[0], :z.shape[1]] = z
        z = full_cm

    tn = z[0, 0]
    fp = z[0, 1]
    fn = z[1, 0]
    tp = z[1, 1]

    text_labels = [
        [f"<b>TN: {tn:,}</b><br>(Верно легитимные)", f"<b>FP: {fp:,}</b><br>(Ложная тревога)"],
        [f"<b>FN: {fn:,}</b><br>(Пропуск фрода)", f"<b>TP: {tp:,}</b><br>(Верно фрод)"]
    ]
    text_labels = [[cell.replace(",", " ") for cell in row] for row in text_labels]

    x = ["Предсказано 0 (Легитимно)", "Предсказано 1 (Фрод)"]
    y = ["Истинно 0 (Легитимно)", "Истинно 1 (Фрод)"]

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=x,
        y=y,
        colorscale="Blues",
        text=text_labels,
        texttemplate="%{text}",
        textfont={"size": 13},
        hoverongaps=False
    ))
    fig.update_layout(
        title=title,
        height=420,
        xaxis=dict(title="Предсказанный класс"),
        yaxis=dict(title="Истинный класс", autorange="reversed")
    )
    return fig
