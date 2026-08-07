from pathlib import Path

from src.metrics import MetricsRecorder, summarize_csv


def test_metrics_recorder_writes_and_summarizes_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "runtime.csv"
    recorder = MetricsRecorder(csv_path)

    recorder.record("embedding", 100.0)
    recorder.record("embedding", 300.0)
    recorder.record("yolo", 33.0)

    summary = summarize_csv(csv_path)

    assert summary["embedding"]["count"] == 2
    assert summary["embedding"]["mean_ms"] == 200.0
    assert summary["yolo"]["mean_ms"] == 33.0

