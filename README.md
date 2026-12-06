# Airbnb Price Prediction — MLOps-проект (ДЗ1)

ML-пайплайн для прогноза **цены за ночь** объявления Airbnb (Лондон): чтение данных из
S3-совместимого хранилища, обучение `sklearn.Pipeline`, упаковка в Docker-образы
обучения и инференса, объединённые Docker Compose с общим volume.

## Задача

По характеристикам объявления — район, тип жилья и комнаты, вместимость, число спален,
санузлов, кроватей, минимальный срок аренды, координаты — предсказать цену за ночь.
Это задача **регрессии**; целевая переменная `price` непрерывная и имеет тяжёлый правый
хвост, поэтому модель обучается на `log1p(price)`.

**Качество** (`HistGradientBoostingRegressor` в Pipeline, честное групповое разбиение):

| Метрика | Значение |
|---|---|
| MAE | ≈ 89 £ |
| Median AE | ≈ 37 £ |
| MdAPE | ≈ 24% |
| R² | ≈ 0.25 (разброс 0.04–0.50 по фолдам) |
| R² при цене ≤ p99 | ≈ 0.59 |

R² нестабилен из-за единичных объявлений стоимостью 10 000–23 000 £: они сильно меняют
дисперсию тестовой выборки. Устойчивые метрики (MAE, MdAPE) — основные. Подробности и
кросс-валидация — в `01_training.ipynb`.

## Данные

[Inside Airbnb](https://insideairbnb.com/get-the-data/) — выгрузка объявлений Airbnb по
Лондону, подготовленная для курса.

| Параметр | Значение |
|---|---|
| S3-хранилище | Yandex Object Storage (`https://storage.yandexcloud.net`, регион `ru-central1`) |
| Бакет | `mlops26-course-bucket` |
| Ключ объекта | `prepared/listings.csv` |
| Размер | 20 151 строка × 13 колонок, 8 986 уникальных `listing_id` |

Данные читаются **напрямую через boto3** — ручное скачивание не требуется. В таблице
несколько снапшотов (`snapshot_date`), поэтому один листинг встречается 1–6 раз.

### Настройка доступа к S3

Ключи в репозитории не хранятся. Задайте их переменными окружения (имена совпадают со
стандартными переменными boto3):

```bash
# Linux / macOS
export AWS_ACCESS_KEY_ID=<ваш ключ>
export AWS_SECRET_ACCESS_KEY=<ваш секрет>

# Windows PowerShell
$env:AWS_ACCESS_KEY_ID="<ваш ключ>"
$env:AWS_SECRET_ACCESS_KEY="<ваш секрет>"
```

Дополнительные переменные (все необязательные, значения по умолчанию — в скобках):

| Переменная | Назначение |
|---|---|
| `AWS_ACCESS_KEY_ID` | ключ доступа к S3 (**обязательно**) |
| `AWS_SECRET_ACCESS_KEY` | секретный ключ (**обязательно**) |
| `S3_ENDPOINT_URL` | endpoint S3-совместимого хранилища (`https://storage.yandexcloud.net`) |
| `S3_REGION` | регион (`ru-central1`) |
| `S3_BUCKET` | имя бакета (`mlops26-course-bucket`) |
| `S3_KEY` | ключ объекта (`prepared/listings.csv`) |
| `MODEL_PATH` | путь к `model.pkl` (`artifacts/model.pkl`) |
| `METADATA_PATH` | путь к метаданным обучения (`artifacts/model_metadata.json`) |
| `API_PORT` | порт публикации API (`8000`) |

Для локального запуска ноутбуков допускается gitignored-файл `secretkeys.py` с переменными
`KEY_ID` и `ACCESS_KEY` (как в семинарском ноутбуке). В Docker он не попадает — там
используются только переменные окружения.

## Структура проекта

```
.
├── 01_training.ipynb          # обучение модели: EDA, разбиение, сравнение моделей, метрики
├── 02_pipeline.ipynb          # sklearn Pipeline, сохранение и загрузка model.pkl
├── airbnb_price/              # переиспользуемый код (ноутбуки и контейнеры используют один и тот же)
│   ├── config.py              # пути, параметры S3, схема признаков
│   ├── data.py                # чтение из S3 через boto3 + fallback на локальный CSV
│   ├── features.py            # ColumnTransformer + модель, сборка Pipeline
│   ├── model.py               # обучение, метрики, pickle save/load
│   ├── train.py               # скрипт обучения (entrypoint контейнера train)
│   ├── api.py                 # FastAPI-приложение (контейнер api)
│   └── serve.py               # запуск uvicorn
├── tests/                     # pytest: данные, пайплайн, сохранение модели, API
├── Dockerfile.train           # образ обучения
├── Dockerfile.api             # образ инференса
├── compose.yaml               # сервисы train → api, общий volume
├── requirements.txt           # зависимости обучения
├── requirements-api.txt       # зависимости API
├── requirements-dev.txt       # зависимости для ноутбуков и тестов
├── pytest.ini                 # настройки pytest
├── .dockerignore              # что не попадает в Docker-образы
├── .env.example               # шаблон переменных окружения
└── .gitignore
```

Артефакты (`artifacts/`, `data/`, `model.pkl`) создаются при запуске и в Git не хранятся.

## Быстрый старт

### Вариант 1: Docker Compose (рекомендуется)

```bash
cp .env.example .env          # вписать AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY
docker compose up --build
```

Если ключи не заданы, `train` завершится с кодом 1 и сообщением, каких переменных не
хватает, а `api` не запустится (это ожидаемое поведение, а не сбой сборки).

Что происходит:

1. `train` собирает образ, читает CSV из S3, обучает Pipeline и сохраняет `model.pkl`
   в volume `airbnb-price-model-volume`, затем завершается с кодом 0.
2. `api` стартует **только после успешного завершения** `train`
   (`depends_on: condition: service_completed_successfully`), монтирует тот же volume
   и загружает модель при старте — без обучения.

Остановить и очистить состояние (включая volume с моделью):

```bash
docker compose down -v
```

### Вариант 2: локальный запуск

```bash
pip install -r requirements-dev.txt

# обучение (данные из S3, артефакт в artifacts/model.pkl)
python -m airbnb_price.train

# API
uvicorn airbnb_price.api:app --host 0.0.0.0 --port 8000
```

Скрипт обучения принимает аргументы (полный список — `python -m airbnb_price.train --help`):

```bash
python -m airbnb_price.train \
  --s3-uri s3://mlops26-course-bucket/prepared/listings.csv \
  --model-path artifacts/model.pkl \
  --learning-rate 0.05 --max-iter 500
```

Если S3 недоступен, скрипт автоматически читает `data/train.csv` (при его наличии).

Ноутбуки открываются в JupyterLab / VS Code из корня репозитория:

```bash
jupyter lab
```

## API

### `POST /predict`

Принимает JSON с признаками объявления и возвращает предсказанную цену за ночь.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5111,
    "longitude": -0.1983,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 4.0,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Ответ:

```json
{"predicted_price": 242.57, "currency": "GBP"}
```

Поля `bathrooms`, `bedrooms`, `beds`, `minimum_nights` необязательны (пропуски заполняет
импутер внутри Pipeline). Незнакомые категории не приводят к ошибке — `OneHotEncoder`
настроен с `handle_unknown="ignore"`.

### Дополнительные эндпоинты

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/health` | статус сервиса и загруженной модели |
| `GET` | `/model-info` | тип модели, признаки и метрики обучения |
| `POST` | `/predict/batch` | пакетный инференс: список объявлений → список цен |

Интерактивная документация — `http://localhost:8000/docs`.

## Тесты

```bash
pytest -q
```

Тесты не требуют S3, обученной модели и запущенного Docker: используются небольшие
синтетические данные и временные файлы. Покрыто: чтение и подготовка данных (с
подменой S3-клиента и проверкой fallback), преобразования Pipeline, число и корректность
предсказаний, сохранение/загрузка `model.pkl`, `POST /predict` через `TestClient`.

## Git-процесс

Работа ведётся не в `main` напрямую: каждая часть — отдельная ветка от актуального
`main`, затем Pull Request, проверка и merge. Перед следующей частью `main` обновляется.

| Ветка | Содержимое |
|---|---|
| `feature/training` | `01_training.ipynb` — EDA, разбиение, обучение, метрики |
| `feature/pipeline` | `02_pipeline.ipynb`, `airbnb_price/features.py`, `airbnb_price/model.py` |
| `feature/docker-batch` | `airbnb_price/train.py`, `Dockerfile.train`, сервис `train` |
| `feature/docker-api` | `airbnb_price/api.py`, `Dockerfile.api`, сервис `api` |

В коммит не попадают `secretkeys.py`, `.env`, `data/`, `artifacts/` — они перечислены
в `.gitignore`. CSV и ключи доступа остаются локально; в README описано, откуда брать
данные и какие переменные окружения задать.

## Воспроизводимость

* Версии зависимостей закреплены в `requirements*.txt`; окружения обучения и API
  используют одинаковые версии `scikit-learn` и `pandas`, поэтому `model.pkl`
  совместим с контейнером инференса.
* Все обучаемые преобразования находятся внутри `Pipeline`, поэтому настраиваются
  только на тренировочной выборке.
* Разбиение train/test — групповое по `listing_id` (`GroupShuffleSplit`): один листинг
  не может попасть сразу в обе выборки. Случайное разбиение завышает метрики.
* `random_state` зафиксирован (42), обучение детерминировано.

## Переменные окружения в Docker

Ключи передаются в `train` через `environment` в `compose.yaml` из окружения хоста
(или `.env`). В образы они не копируются: `.dockerignore` исключает `secretkeys.py` и
`.env*`, а `Dockerfile.*` копируют только `airbnb_price/` и `requirements*.txt`.
