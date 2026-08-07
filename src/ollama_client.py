from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class OllamaResponse:
    text: str
    elapsed_seconds: float
    tokens_per_second: float | None
    raw: dict[str, Any]


class OllamaClient:
    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "qwen3.5:2b",
        timeout_seconds: int = 180,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str, image_path: str | Path | None = None, format_json: bool = False) -> OllamaResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        if format_json:
            payload["format"] = "json"
        if image_path:
            payload["images"] = [base64.b64encode(Path(image_path).read_bytes()).decode("ascii")]

        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach Ollama at {self.host}: {exc}") from exc

        elapsed = time.perf_counter() - start
        eval_count = raw.get("eval_count")
        eval_duration_ns = raw.get("eval_duration")
        tokens_per_second = None
        if eval_count and eval_duration_ns:
            tokens_per_second = float(eval_count) / (float(eval_duration_ns) / 1_000_000_000)
        elif elapsed > 0 and eval_count:
            tokens_per_second = float(eval_count) / elapsed

        return OllamaResponse(
            text=raw.get("response", "").strip(),
            elapsed_seconds=elapsed,
            tokens_per_second=tokens_per_second,
            raw=raw,
        )
