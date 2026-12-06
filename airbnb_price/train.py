"""Скрипт обучения модели (точка входа контейнера ``train``).

Выполняет полный цикл без Jupyter: чтение данных из S3 → предобработка →
обучение Pipeline → оценка на тесте → сохранение ``model.pkl`` в volume.
Контейнер завершается с кодом 0 при успехе.

Примеры:
    python -m airbnb_price.train
    python -m airbnb_price.train --s3-uri s3://bucket/prepared/listings.csv
    python -m airbnb_price.train --model-path /app/models/model.pkl
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path
from typing import Sequence

from .config import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_S3_BUCKET,
    DEFAULT_S3_KEY,
    LOCAL_DATA_PATH,
    get_s3_settings,
)
from .data import load_dataset
from .model import fit_and_evaluate, save_metadata, save_model

logger = logging.getLogger("airbnb_price.train")


def build_parser() -> argparse.ArgumentParser:
    """CLI-аргументы скрипта обучения."""
    parser = argparse.ArgumentParser(
        description="Обучение sklearn Pipeline для прогноза цены объявления Airbnb.",
    )
    source = parser.add_argument_group("источник данных")
    source.add_argument(
        "--s3-uri",
        default=None,
        help="URI вида s3://bucket/key; приоритетнее --bucket/--key.",
    )
    source.add_argument("--bucket", default=DEFAULT_S3_BUCKET, help="Имя бакета S3.")
    source.add_argument("--key", default=DEFAULT_S3_KEY, help="Ключ объекта в бакете.")
    source.add_argument(
        "--local-path",
        default=str(LOCAL_DATA_PATH),
        help="Локальный CSV на случай недоступности S3 (пустая строка — отключить).",
    )
    model_group = parser.add_argument_group("артефакты")
    model_group.add_argument(
        "--model-path",
        default=str(DEFAULT_MODEL_PATH),
        help="Куда сохранить обученный Pipeline (model.pkl).",
    )
    model_group.add_argument(
        "--metadata-path",
        default=str(DEFAULT_METADATA_PATH),
        help="Куда сохранить метаданные обучения (JSON).",
    )
    params = parser.add_argument_group("параметры обучения")
    params.add_argument("--test-size", type=float, default=0.2, help="Доля теста.")
    params.add_argument("--random-state", type=int, default=42)
    params.add_argument("--learning-rate", type=float, default=0.05)
    params.add_argument("--max-iter", type=int, default=500)
    params.add_argument("--max-leaf-nodes", type=int, default=31)
    params.add_argument("--min-samples-leaf", type=int, default=20)
    params.add_argument("--l2-regularization", type=float, default=1.0)
    params.add_argument(
        "--random-split",
        action="store_true",
        help="Случайное разбиение вместо группового по listing_id (для сравнения).",
    )
    parser.add_argument("--log-level", default="INFO", help="Уровень логирования.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Запускает обучение. Возвращает код выхода процесса."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )

    settings = get_s3_settings(
        bucket=args.bucket,
        key=args.key,
    )
    logger.info("Источник данных: %s", settings.describe())

    local_path = Path(args.local_path) if args.local_path else None
    if local_path is not None and not local_path.is_file():
        logger.warning("Локальный fallback отсутствует: %s", local_path)
        local_path = None

    if not settings.has_credentials:
        logger.error(
            "Не найдены ключи доступа к S3. Задайте переменные окружения "
            "%s и %s (в Docker они передаются через compose.yaml/.env, "
            "локально — через export или файл secretkeys.py).",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        )
        if local_path is None:
            return 1

    try:
        frame = load_dataset(
            s3_uri=args.s3_uri,
            bucket=args.bucket,
            key=args.key,
            local_path=local_path,
        )
    except Exception:  # noqa: BLE001 - контейнер должен явно упасть с кодом 1
        logger.error("Не удалось прочитать данные:\n%s", traceback.format_exc())
        return 1

    logger.info("Загружено %d строк, %d колонок", *frame.shape)

    model_params = {
        "learning_rate": args.learning_rate,
        "max_iter": args.max_iter,
        "max_leaf_nodes": args.max_leaf_nodes,
        "min_samples_leaf": args.min_samples_leaf,
        "l2_regularization": args.l2_regularization,
        "random_state": args.random_state,
    }

    try:
        model, metrics, train_frame, test_frame = fit_and_evaluate(
            frame,
            test_size=args.test_size,
            random_state=args.random_state,
            model_params=model_params,
            group_aware=not args.random_split,
        )
    except Exception:  # noqa: BLE001
        logger.error("Ошибка обучения:\n%s", traceback.format_exc())
        return 1

    logger.info("Train: %d строк, test: %d строк", len(train_frame), len(test_frame))
    logger.info("Метрики на тесте: %s", metrics)

    model_path = save_model(model, args.model_path)
    logger.info("Модель сохранена: %s (%.1f КБ)", model_path, model_path.stat().st_size / 1024)

    metadata = {
        "metrics": metrics.as_dict(),
        "n_train": len(train_frame),
        "n_test": len(test_frame),
        "target": "price",
        "split": "random" if args.random_split else f"group({args.test_size})",
        "params": model_params,
        "source": {
            "bucket": settings.bucket,
            "key": settings.key,
            "endpoint_url": settings.endpoint_url,
        },
        "model_path": str(model_path),
    }
    metadata_path = save_metadata(metadata, args.metadata_path)
    logger.info("Метаданные сохранены: %s", metadata_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
