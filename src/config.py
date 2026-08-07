from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720


@dataclass
class CameraStreamConfig:
    id: str = "front_door"
    name: str = "Front Door"
    source: int | str = 0
    width: int = 1280
    height: int = 720
    enabled: bool = True


@dataclass
class DetectionConfig:
    model_path: str = "models/yolo11n.engine"
    confidence: float = 0.35
    classes: list[str] = field(default_factory=lambda: ["person", "car", "truck", "backpack", "handbag", "suitcase"])
    min_box_area: int = 2500
    cooldown_seconds: float = 5.0


@dataclass
class EmbeddingConfig:
    model_name: str = "ViT-B-32"
    pretrained: str = "openai"
    device: str = "cpu"


@dataclass
class VectorDBConfig:
    path: str = "chroma"
    collection: str = "security_events"


@dataclass
class LLMConfig:
    provider: str = "ollama"
    host: str = "http://localhost:11434"
    model: str = "qwen3.5:2b"
    timeout_seconds: int = 180


@dataclass
class PathsConfig:
    crops: str = "crops"
    alerts: str = "alerts"
    benchmarks: str = "benchmarks"


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    streams: list[CameraStreamConfig] = field(default_factory=lambda: [CameraStreamConfig()])
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vectordb: VectorDBConfig = field(default_factory=VectorDBConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


def _merge_dataclass(instance: Any, values: dict[str, Any]) -> Any:
    for key, value in values.items():
        current = getattr(instance, key, None)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _merge_dataclass(current, value)
        elif hasattr(instance, key):
            setattr(instance, key, value)
    return instance


def load_config(path: str | Path = "configs/default.json") -> AppConfig:
    config = AppConfig()
    path = Path(path)
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
            if "ollama" in data and "llm" not in data:
                data["llm"] = {"provider": "ollama", **data["ollama"]}
            if "streams" in data:
                data["streams"] = [CameraStreamConfig(**stream) for stream in data["streams"]]
            elif "camera" in data:
                camera = data["camera"]
                data["streams"] = [
                    CameraStreamConfig(
                        id="camera_0",
                        name="Camera 0",
                        source=camera.get("index", 0),
                        width=camera.get("width", 1280),
                        height=camera.get("height", 720),
                    )
                ]
            _merge_dataclass(config, data)
    return config


def ensure_paths(config: AppConfig) -> None:
    for folder in (config.paths.crops, config.paths.alerts, config.paths.benchmarks, config.vectordb.path):
        Path(folder).mkdir(parents=True, exist_ok=True)
