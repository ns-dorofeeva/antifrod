---
title: Antifrod Self-Learning
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Обнаружение мошеннических транзакций (Antifrod Self-Learning)

Интерактивное веб-приложение на базе Streamlit и scikit-learn для сравнения статических и адаптивных (самообучающихся) моделей машинного обучения в потоковом режиме обнаружения мошеннических транзакций.

## Основные возможности
- Обучение и сравнение классификаторов: Logistic Regression, Random Forest, SVM, KNN, Gradient Boosting, Naive Bayes.
- Ручное самообучение моделей (Функция 1) и режим имитации потока данных в реальном времени (Функция 2).
- Оценка качества по метрикам PR-AUC, ROC-AUC, F1-Score, Recall, матрице ошибок и финансовому эффекту.
- Встроенный демонстрационный датасет `data/creditcard_sample.csv`.
