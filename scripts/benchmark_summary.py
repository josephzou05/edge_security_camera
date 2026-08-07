from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import summarize_csv


def run(csv_path: str) -> None:
    if not Path(csv_path).exists():
        print(f"Benchmark CSV not found: {csv_path}")
        return
    summary = summarize_csv(csv_path)
    if not summary:
        print("No benchmark rows found.")
        return
    for name, values in summary.items():
        print(
            f"{name}: count={int(values['count'])} "
            f"mean={values['mean']:.1f} {values['unit']} "
            f"min={values['min']:.1f} {values['unit']} "
            f"max={values['max']:.1f} {values['unit']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize latency CSVs emitted by main.py.")
    parser.add_argument("csv", nargs="?", default=str(Path("benchmarks") / "runtime.csv"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.csv)
