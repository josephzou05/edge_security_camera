from __future__ import annotations

from pathlib import Path
from typing import Protocol

from src.config import AppConfig
from src.ollama_client import OllamaClient, OllamaResponse


class LLMClient(Protocol):
    def generate(self, prompt: str, image_path: str | Path | None = None, format_json: bool = False) -> OllamaResponse:
        ...


def create_llm_client(config: AppConfig) -> LLMClient:
    provider = config.llm.provider.lower()
    if provider == "ollama":
        return OllamaClient(config.llm.host, config.llm.model, timeout_seconds=config.llm.timeout_seconds)

    raise ValueError(
        f"Unsupported LLM provider '{config.llm.provider}'. "
        "Add a client in src/llm.py, then set llm.provider in configs/default.json."
    )

