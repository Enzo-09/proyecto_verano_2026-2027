"""Tests unitarios para el ejecutor por lotes (`src/batch.py` y CLI `batch`)."""

from __future__ import annotations

from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from src.batch import (
    ERROR_LOG_FILENAME,
    SingleJobExecution,
    load_batch_queue,
    print_batch_summary,
    run_batch,
)
from src.cli import app
from src.db import get_job
from src.models import ChannelConfig


def test_batch_isolates_failure_and_completes_other_jobs(tmp_path: Path) -> None:
    """Simula 3 jobs donde el #2 lanza una excepción; #1 y #3 deben terminar `completed`."""
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "batch.db"
    calls: list[tuple[str, str, bool]] = []

    def fake_runner(
        channel_cfg: ChannelConfig,
        *,
        job_id: str,
        test_mode: bool,
        force: bool,
        clean_tmp: bool,
        runs_dir: str | Path,
        channels_dir: str | Path,
        db_path: str | Path | None,
    ) -> SingleJobExecution:
        calls.append((job_id, channel_cfg.channel_id, test_mode))
        if len(calls) == 2:
            raise RuntimeError("Fallo simulado en renderizado de video del job #2")
        return SingleJobExecution(
            job_id=job_id,
            video_duration_sec=38.5 if len(calls) == 1 else 41.2,
            estimated_cost_usd=0.05 if len(calls) == 1 else 0.07,
        )

    result = run_batch(
        channel="demo_en",
        count=3,
        test_mode=True,
        runs_dir=runs_dir,
        channels_dir="channels",
        db_path=db_path,
        job_runner=fake_runner,
    )

    assert len(calls) == 3
    assert len(result.jobs) == 3
    assert result.completed_count == 2
    assert result.failed_count == 1
    assert result.stopped_by_budget is False
    assert result.total_cost_usd == pytest.approx(0.12)

    job1, job2, job3 = result.jobs
    assert job1.status == "completed"
    assert job1.video_duration_sec == pytest.approx(38.5)
    assert job2.status == "failed"
    assert job2.video_duration_sec is None
    assert job3.status == "completed"
    assert job3.video_duration_sec == pytest.approx(41.2)

    # Verificar error.log del job #2
    error_log = runs_dir / job2.job_id / ERROR_LOG_FILENAME
    assert job2.error_log_path == error_log
    assert error_log.is_file()
    log_text = error_log.read_text(encoding="utf-8")
    assert "RuntimeError: Fallo simulado en renderizado de video del job #2" in log_text
    assert "Traceback (resumido):" in log_text

    # Verificar estado y error_message en SQLite
    db_job1 = get_job(job1.job_id, db_path=db_path)
    db_job2 = get_job(job2.job_id, db_path=db_path)
    db_job3 = get_job(job3.job_id, db_path=db_path)
    assert db_job1 is not None and db_job1["status"] == "completed"
    assert db_job2 is not None and db_job2["status"] == "failed"
    assert db_job2["error_message"] is not None
    assert "RuntimeError: Fallo simulado en renderizado de video del job #2" in db_job2["error_message"]
    assert db_job3 is not None and db_job3["status"] == "completed"


def test_batch_respects_max_cost_usd(tmp_path: Path) -> None:
    """Detiene limpiamente nuevos jobs cuando el costo acumulado alcanza `--max-cost-usd`."""
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "budget.db"
    executed: list[str] = []

    def expensive_runner(
        channel_cfg: ChannelConfig,
        *,
        job_id: str,
        **kwargs: object,
    ) -> SingleJobExecution:
        executed.append(job_id)
        return SingleJobExecution(
            job_id=job_id,
            video_duration_sec=40.0,
            estimated_cost_usd=0.60,
        )

    result = run_batch(
        channel="demo_en",
        count=3,
        test_mode=True,
        max_cost_usd=1.00,
        runs_dir=runs_dir,
        channels_dir="channels",
        db_path=db_path,
        job_runner=expensive_runner,
    )

    assert len(executed) == 2
    assert result.completed_count == 2
    assert result.failed_count == 0
    assert result.stopped_by_budget is True
    assert result.skipped_due_to_budget == 1
    assert result.total_cost_usd == pytest.approx(1.20)


def test_batch_yaml_queue_and_example_file(tmp_path: Path) -> None:
    """Valida carga de `queues/example_batch.yaml` y ejecución desde un YAML de cola."""
    example_items = load_batch_queue(Path("queues/example_batch.yaml"))
    assert len(example_items) >= 1
    assert example_items[0].channel == "demo_en"

    queue_file = tmp_path / "nightly.yaml"
    queue_file.write_text(
        "- channel: demo_en\n"
        "  count: 2\n"
        "  test_mode: true\n"
        "- channel: misterio_es\n"
        "  count: 1\n"
        "  test_mode: false\n",
        encoding="utf-8",
    )

    seen: list[tuple[str, bool]] = []

    def stub_runner(
        channel_cfg: ChannelConfig,
        *,
        job_id: str,
        test_mode: bool,
        **kwargs: object,
    ) -> SingleJobExecution:
        seen.append((channel_cfg.channel_id, test_mode))
        return SingleJobExecution(job_id=job_id, video_duration_sec=35.0, estimated_cost_usd=0.01)

    result = run_batch(
        queue_path=queue_file,
        runs_dir=tmp_path / "runs",
        channels_dir="channels",
        db_path=tmp_path / "queue.db",
        job_runner=stub_runner,
    )

    assert seen == [("demo_en", True), ("demo_en", True), ("misterio_es", False)]
    assert result.completed_count == 3

    # Verificar tabla Rich
    capture_console = Console(record=True, width=120)
    print_batch_summary(result, target_console=capture_console)
    output = capture_console.export_text()
    assert "Resumen de ejecución batch" in output
    assert "demo_en" in output
    assert "misterio_es" in output
    assert "completed" in output


def test_cli_batch_command_invokes_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifica el subcomando `batch` vía Typer CliRunner con `--channel` y `--count`."""
    import src.batch as batch_mod

    def fake_pipeline(
        channel_cfg: ChannelConfig,
        *,
        job_id: str,
        test_mode: bool = False,
        **kwargs: object,
    ) -> SingleJobExecution:
        return SingleJobExecution(job_id=job_id, video_duration_sec=36.0, estimated_cost_usd=0.0)

    monkeypatch.setattr(batch_mod, "run_single_job_pipeline", fake_pipeline)
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "cli_batch.db"))

    original_run_batch = batch_mod.run_batch

    def patched_run_batch(**kwargs: object) -> batch_mod.BatchRunResult:
        kwargs["runs_dir"] = tmp_path / "runs"
        kwargs["db_path"] = tmp_path / "cli_batch.db"
        return original_run_batch(**kwargs)

    monkeypatch.setattr(batch_mod, "run_batch", patched_run_batch)

    runner = CliRunner()
    cli_result = runner.invoke(app, ["batch", "--channel", "demo_en", "--count", "2", "--test-mode"])

    assert cli_result.exit_code == 0, cli_result.stdout
    assert "Resumen de ejecución batch" in cli_result.stdout
    assert "Completados: 2" in cli_result.stdout
