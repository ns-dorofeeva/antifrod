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


def is_model_fitted(model_obj):
    # Проверка наличия обученных весов у объекта классификатора
    return (
        hasattr(model_obj, "classes_")
        or hasattr(model_obj, "estimators_")
        or hasattr(model_obj, "coef_")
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
    return None
