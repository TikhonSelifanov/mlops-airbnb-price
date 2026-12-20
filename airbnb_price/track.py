"""Скрипт логирования эксперимента в MLflow без Jupyter.

Повторяет то, что делает ноутбук ``03_mlflow.ipynb``, но запускается из
терминала: читает данные, обучает Pipeline и записывает запуск в MLflow.

Примеры:
    python -m airbnb_price.track --run-name baseline
    python -m airbnb_price.track --learning-rate 0.15 --max-iter 300
    python -m airbnb_price.track --compare
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path
from typing import Sequence

import pandas as pd

from .config import DEFAULT_MODEL_PATH, DEFAULT_S3_BUCKET, DEFAULT_S3_KEY, LOCAL_DATA_PATH
from .data import load_dataset
from .tracking import (
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_EXPERIMENT,
    compare_runs,
    init_mlflow,
    train_and_log,
)

logger = logging.getLogger("airbnb_price.track")


def build_parser() -> argparse.ArgumentParser:
    """CLI-аргументы скрипта логирования."""
    parser = argparse.ArgumentParser(
        description="Обучение Pipeline с логированием запуска в MLflow (без сервера).",
    )
    source = parser.add_argument_group("источник данных")
    source.add_argument("--s3-uri", default=None, help="URI вида s3://bucket/key.")
    source.add_argument("--bucket", default=DEFAULT_S3_BUCKET)
    source.add_argument("--key", default=DEFAULT_S3_KEY)
    source.add_argument(
        "--local-path",
        default=str(LOCAL_DATA_PATH),
        help="Локальный CSV на случай недоступности S3 (пустая строка — отключить).",
    )

    tracking = parser.add_argument_group("MLflow")
    tracking.add_argument("--experiment", default=DEFAULT_EXPERIMENT, help="Имя эксперимента.")
    tracking.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="Файл базы трекинга.")
    tracking.add_argument(
        "--artifact-path", default=str(DEFAULT_ARTIFACT_PATH), help="Каталог артефактов."
    )
    tracking.add_argument("--run-name", default=None, help="Имя запуска.")
    tracking.add_argument(
        "--tag",
        action="append",
        default=[],
        metavar="КЛЮЧ=ЗНАЧЕНИЕ",
        help="Тег запуска (можно указать несколько раз).",
    )
    tracking.add_argument(
        "--compare",
        action="store_true",
        help="Не обучать, а вывести таблицу сравнения существующих запусков.",
    )

    params = parser.add_argument_group("параметры обучения")
    params.add_argument("--test-size", type=float, default=0.2)
    params.add_argument("--random-state", type=int, default=42)
    params.add_argument("--learning-rate", type=float, default=0.05)
    params.add_argument("--max-iter", type=int, default=500)
    params.add_argument("--max-leaf-nodes", type=int, default=31)
    params.add_argument("--min-samples-leaf", type=int, default=20)
    params.add_argument("--l2-regularization", type=float, default=1.0)
    params.add_argument(
        "--model-path",
        default=None,
        help=f"Дополнительно сохранить model.pkl (например, {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def parse_tags(raw: Sequence[str]) -> dict[str, str]:
    """Преобразует ``["k=v", ...]`` в словарь.

    Raises:
        ValueError: элемент без ``=`` или с пустым ключом.
    """
    tags: dict[str, str] = {}
    for item in raw:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"Тег должен иметь вид КЛЮЧ=ЗНАЧЕНИЕ, получено: {item!r}")
        tags[key.strip()] = value.strip()
    return tags


def main(argv: Sequence[str] | None = None) -> int:
    """Логирует запуск или печатает сравнение. Возвращает код выхода."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )

    try:
        tags = parse_tags(args.tag)
    except ValueError as error:
        logger.error("%s", error)
        return 1

    init_mlflow(
        args.experiment,
        db_path=args.db_path,
        artifact_path=args.artifact_path,
    )

    if args.compare:
        table = compare_runs(args.experiment)
        if table.empty:
            logger.warning("В эксперименте %s ещё нет запусков.", args.experiment)
            return 0
        print(table.to_string(index=False))
        return 0

    local_path = Path(args.local_path) if args.local_path else None
    if local_path is not None and not local_path.is_file():
        logger.warning("Локальный fallback отсутствует: %s", local_path)
        local_path = None

    try:
        frame = load_dataset(
            s3_uri=args.s3_uri,
            bucket=args.bucket,
            key=args.key,
            local_path=local_path,
        )
    except Exception:  # noqa: BLE001 - скрипт должен явно упасть с кодом 1
        logger.error("Не удалось прочитать данные:\n%s", traceback.format_exc())
        return 1

    logger.info("Загружено %d строк", len(frame))

    model_params = {
        "learning_rate": args.learning_rate,
        "max_iter": args.max_iter,
        "max_leaf_nodes": args.max_leaf_nodes,
        "min_samples_leaf": args.min_samples_leaf,
        "l2_regularization": args.l2_regularization,
        "random_state": args.random_state,
    }

    try:
        run_id = train_and_log(
            frame,
            model_params=model_params,
            run_name=args.run_name,
            tags=tags,
            test_size=args.test_size,
            random_state=args.random_state,
            experiment=args.experiment,
            db_path=args.db_path,
            artifact_path=args.artifact_path,
            model_path=args.model_path,
        )
    except Exception:  # noqa: BLE001
        logger.error("Ошибка обучения или логирования:\n%s", traceback.format_exc())
        return 1

    logger.info("Запуск залогирован: run_id=%s", run_id)
    print(compare_runs(args.experiment).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())