from __future__ import annotations

import csv
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Iterator


@dataclass
class MetricEvent:
    name: str
    value: float
    unit: str = "ms"
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def milliseconds(self) -> float:
        return self.value


class MetricsRecorder:
    def __init__(self, csv_path: str | Path | None = None) -> None:
        self.events: list[MetricEvent] = []
        self.csv_path = Path(csv_path) if csv_path else None
        if self.csv_path:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def timer(self, name: str, **metadata: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            self.record(name, elapsed, metadata, unit="ms")

    def record(
        self,
        name: str,
        value: float,
        metadata: dict[str, str] | None = None,
        unit: str = "ms",
    ) -> None:
        event = MetricEvent(name=name, value=value, unit=unit, metadata=metadata or {})
        self.events.append(event)
        if self.csv_path:
            exists = self.csv_path.exists()
            with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["name", "value", "unit", "metadata"])
                if not exists:
                    writer.writeheader()
                writer.writerow(
                    {
                        "name": event.name,
                        "value": f"{event.value:.3f}",
                        "unit": event.unit,
                        "metadata": event.metadata,
                    }
                )

    def summary(self) -> dict[str, dict[str, float]]:
        grouped: dict[tuple[str, str], list[float]] = {}
        for event in self.events:
            grouped.setdefault((event.name, event.unit), []).append(event.value)
        return {
            name: {
                "count": float(len(values)),
                "mean": mean(values),
                "min": min(values),
                "max": max(values),
                "mean_ms": mean(values) if unit == "ms" else mean(values),
                "min_ms": min(values) if unit == "ms" else min(values),
                "max_ms": max(values) if unit == "ms" else max(values),
                "unit": unit,
            }
            for (name, unit), values in grouped.items()
        }


def summarize_csv(path: str | Path) -> dict[str, dict[str, float]]:
    grouped: dict[tuple[str, str], list[float]] = {}
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = row.get("value") or row.get("milliseconds")
            unit = row.get("unit") or "ms"
            grouped.setdefault((row["name"], unit), []).append(float(value))
    return {
        name: {
            "count": float(len(values)),
            "mean": mean(values),
            "min": min(values),
            "max": max(values),
            "mean_ms": mean(values) if unit == "ms" else mean(values),
            "min_ms": min(values) if unit == "ms" else min(values),
            "max_ms": max(values) if unit == "ms" else max(values),
            "unit": unit,
        }
        for (name, unit), values in grouped.items()
    }
