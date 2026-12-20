"""Пакет для курсового проекта: прогноз цены объявления Airbnb (Лондон).

Модули:
    config    — пути, параметры S3, схема признаков;
    data      — чтение данных из S3 (boto3) с локальным fallback;
    features  — ColumnTransformer для числовых и категориальных признаков;
    model     — сборка, сохранение и загрузка sklearn Pipeline;
    tracking  — логирование ранов в MLflow (SQLite, без сервера);
    track     — скрипт логирования рана без Jupyter;
    batch     — CSV с предсказаниями для Streamlit-дашборда;
    train     — скрипт обучения (точка входа контейнера train);
    api       — FastAPI-приложение (контейнер api);
    serve     — запуск uvicorn.
"""

__version__ = "0.2.0"
