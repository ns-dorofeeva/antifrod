# src/models.py
"""
Модуль инициализации и валидации моделей машинного обучения scikit-learn.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.base import BaseEstimator, ClassifierMixin


class KMeansFraudClassifier(BaseEstimator, ClassifierMixin):
    """
    Классификатор на основе кластеризации K-Means для обнаружения аномалий/мошенничества.
    Обучает k кластеров, вычисляет эмпирическую вероятность фрода в каждом кластере
    и объединяет ее с расстоянием до центроидов.
    """
    def __init__(self, n_clusters=8, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = None
        self.cluster_fraud_probs_ = None

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X_mat = np.asarray(X, dtype=float)
        y_vec = np.asarray(y, dtype=int)

        k = min(self.n_clusters, max(2, len(X_mat) // 25))
        self.kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
        labels = self.kmeans.fit_predict(X_mat)

        prior = float(np.mean(y_vec)) if len(y_vec) > 0 else 0.01
        self.cluster_fraud_probs_ = np.zeros(k)
        for c in range(k):
            mask = (labels == c)
            cnt = int(np.sum(mask))
            if cnt > 0:
                frauds = int(np.sum(y_vec[mask]))
                # Байесовское сглаживание к априорной доле мошенничества
                self.cluster_fraud_probs_[c] = (frauds + prior * 10) / (cnt + 10)
            else:
                self.cluster_fraud_probs_[c] = prior

        return self

    def predict_proba(self, X):
        if hasattr(X, "columns") and hasattr(self, "feature_names_in_"):
            expected = list(self.feature_names_in_)
            if list(X.columns) != expected:
                X = X.reindex(columns=expected, fill_value=0)
        X_mat = np.asarray(X, dtype=float)

        distances = self.kmeans.transform(X_mat)
        nearest_clusters = np.argmin(distances, axis=1)
        base_probs = self.cluster_fraud_probs_[nearest_clusters]

        min_dist = np.min(distances, axis=1)
        dist_med = float(np.median(min_dist))
        dist_scale = dist_med if dist_med > 1e-6 else 1.0
        anomaly_factor = 1.0 / (1.0 + np.exp(-1.5 * (min_dist - dist_scale) / dist_scale))

        fraud_prob = np.clip(0.7 * base_probs + 0.3 * anomaly_factor, 0.0, 1.0)
        legit_prob = 1.0 - fraud_prob
        return np.column_stack([legit_prob, fraud_prob])

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)


def is_model_fitted(model_obj):
    # Проверка наличия обученных весов у объекта классификатора
    return (
        hasattr(model_obj, "classes_")
        or hasattr(model_obj, "estimators_")
        or hasattr(model_obj, "coef_")
        or (hasattr(model_obj, "kmeans") and getattr(model_obj, "kmeans") is not None)
    )


def instantiate_model(name, random_state=42):
    # Создание свежего экземпляра классификатора по имени алгоритма
    if name == "Logistic Regression":
        return LogisticRegression(
            max_iter=10000,
            class_weight="balanced",
            random_state=random_state
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1
        )
    if name == "SVM":
        return SVC(
            probability=True,
            class_weight="balanced",
            random_state=random_state
        )
    if name == "KNN":
        return KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=-1
        )
    if name == "Gradient Boosting":
        return HistGradientBoostingClassifier(
            max_iter=200,
            early_stopping=True,
            random_state=random_state
        )
    if name == "Naive Bayes":
        return GaussianNB()
    if name == "K-Means (Кластеризация)":
        return KMeansFraudClassifier(
            n_clusters=8,
            random_state=random_state
        )
    return None
