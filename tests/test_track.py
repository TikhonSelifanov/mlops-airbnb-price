"""Тесты CLI-скрипта логирования ``airbnb_price.track`` (без сети и без S3)."""

from __future__ import annotations

import mlflow
import pytest

from airbnb_price import tracking
from airbnb_price.track import build_parser, main, parse_tags


def test_parse_tags_converts_key_value_pairs():
    assert parse_tags(["stage=hw2", "owner = team"]) == {"stage": "hw2", "owner": "team"}


def test_parse_tags_keeps_equals_inside_value():
    assert parse_tags(["note=a=b"]) == {"note": "a=b"}


@pytest.mark.parametrize("bad", ["stage", "=value", "   =x"])
def test_parse_tags_rejects_bad_input(bad: str):
    with pytest.raises(ValueError):
        parse_tags([bad])


def test_parser_defaults_match_project_settings():
    args = build_parser().parse_args([])
    assert args.experiment == tracking.DEFAULT_EXPERIMENT
    assert args.db_path == str(tracking.DEFAULT_DB_PATH)
    assert args.compare is False


def test_main_rejects_bad_tag(tmp_path, caplog):
    code = main(["--tag", "broken", "--db-path", str(tmp_path / "m.db")])
    assert code == 1
    assert "КЛЮЧ=ЗНАЧЕНИЕ" in caplog.text


def test_compare_on_empty_experiment_exits_zero(tmp_path, capsys):
    """--compare на пустом эксперименте — не ошибка, а пустой отчёт."""
    code = main(
        [
            "--compare",
            "--experiment",
            "empty-experiment",
            "--db-path",
            str(tmp_path / "m.db"),
            "--artifact-path",
            str(tmp_path / "artifacts"),
        ]
    )
    assert code == 0
    assert (tmp_path / "m.db").is_file()


def test_compare_prints_existing_run(tmp_path, synthetic_frame, capsys):
    """После логирования рана --compare печатает его в таблице."""
    db_path = tmp_path / "m.db"
    artifact_path = tmp_path / "artifacts"
    run_id = tracking.train_and_log(
        synthetic_frame,
        model_params={"max_iter": 15},
        run_name="cli-run",
        db_path=db_path,
        artifact_path=artifact_path,
    )

    code = main(
        [
            "--compare",
            "--experiment",
            tracking.DEFAULT_EXPERIMENT,
            "--db-path",
            str(db_path),
            "--artifact-path",
            str(artifact_path),
        ]
    )

    captured = capsys.readouterr().out
    assert code == 0
    assert run_id in captured
    assert "cli-run" in captured


def test_main_fails_on_missing_data_without_local_fallback(tmp_path, monkeypatch):
    """Нет S3, нет локального файла → код 1, а не трейсбек наружу."""
    from botocore.exceptions import EndpointConnectionError

    class _FailingClient:
        def get_object(self, Bucket, Key):  # noqa: N803 - имена как в boto3
            raise EndpointConnectionError(endpoint_url="https://example.invalid")

    monkeypatch.setattr("airbnb_price.data.make_s3_client", lambda settings: _FailingClient())

    code = main(
        [
            "--bucket",
            "nonexistent-bucket-for-tests",
            "--key",
            "missing.csv",
            "--local-path",
            str(tmp_path / "absent.csv"),
            "--db-path",
            str(tmp_path / "m.db"),
            "--artifact-path",
            str(tmp_path / "artifacts"),
            "--log-level",
            "CRITICAL",
        ]
    )
    assert code == 1
    assert mlflow.search_runs(experiment_names=[tracking.DEFAULT_EXPERIMENT]) is not None