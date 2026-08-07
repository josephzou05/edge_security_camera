import json
from pathlib import Path

from src.config import load_config


def test_loads_multiple_streams(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "streams": [
                    {"id": "front", "name": "Front Door", "source": 0},
                    {"id": "driveway", "name": "Driveway", "source": "rtsp://example/stream", "enabled": False},
                ]
            }
        )
    )

    config = load_config(path)

    assert len(config.streams) == 2
    assert config.streams[0].id == "front"
    assert config.streams[1].source == "rtsp://example/stream"
    assert not config.streams[1].enabled


def test_legacy_camera_config_becomes_stream(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"camera": {"index": 2, "width": 640, "height": 480}}))

    config = load_config(path)

    assert len(config.streams) == 1
    assert config.streams[0].source == 2
    assert config.streams[0].width == 640
    assert config.streams[0].height == 480
