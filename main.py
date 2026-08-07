from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

from src.config import CameraStreamConfig, ensure_paths, load_config
from src.embedding import ClipEmbedder
from src.metrics import MetricsRecorder
from src.triggers import Detection, TriggerPolicy
from src.vectordb import EventVectorDB


def _load_yolo(model_path: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("ultralytics is missing. Install requirements on the Jetson before running main.py.") from exc
    return YOLO(model_path)


def _open_stream(stream: CameraStreamConfig) -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python is missing. Install requirements before opening the camera.") from exc

    capture = cv2.VideoCapture(stream.source)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, stream.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, stream.height)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open stream '{stream.id}' from source {stream.source!r}")
    return capture


def _detections_from_result(result: Any) -> list[Detection]:
    names = result.names
    detections: list[Detection] = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
        detections.append(Detection(label=label, confidence=confidence, xyxy=(x1, y1, x2, y2)))
    return detections


def _save_crop(
    frame: Any,
    detection: Detection,
    frame_number: int,
    crops_dir: str,
    stream_id: str,
) -> tuple[str, str]:
    import cv2

    timestamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    x1, y1, x2, y2 = detection.xyxy
    crop = frame[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
    filename = f"{timestamp}_{stream_id}_frame{frame_number}_{detection.label}.jpg"
    path = Path(crops_dir) / filename
    cv2.imwrite(str(path), crop)
    return str(path), timestamp


def _process_frame(
    frame: Any,
    frame_number: int,
    stream: CameraStreamConfig,
    yolo: Any,
    embedder: ClipEmbedder,
    vectordb: EventVectorDB,
    policy: TriggerPolicy,
    metrics: MetricsRecorder,
    crops_dir: str,
    confidence: float,
) -> None:
    with metrics.timer("yolo", stream_id=stream.id):
        results = yolo(frame, conf=confidence, verbose=False)

    for result in results:
        for detection in _detections_from_result(result):
            should_store, reason = policy.should_store(detection)
            if not should_store:
                continue

            image_path, timestamp = _save_crop(frame, detection, frame_number, crops_dir, stream.id)
            with metrics.timer("embedding", stream_id=stream.id):
                embedding = embedder.embed_image(image_path)
            with metrics.timer("chroma_add", stream_id=stream.id):
                event_id = vectordb.add_event(
                    embedding.vector,
                    image_path=image_path,
                    label=detection.label,
                    timestamp=timestamp,
                    metadata={
                        "camera_id": stream.id,
                        "camera_name": stream.name,
                        "stream_source": str(stream.source),
                        "confidence": detection.confidence,
                        "box_xyxy": json.dumps(list(detection.xyxy)),
                        "trigger_reason": reason,
                        "frame": frame_number,
                    },
                )
            print(f"stored {detection.label} event {event_id} from {stream.id} at {image_path}")


def run(config_path: str, max_frames: int | None = None) -> None:
    config = load_config(config_path)
    ensure_paths(config)

    metrics = MetricsRecorder(Path(config.paths.benchmarks) / "runtime.csv")
    yolo = _load_yolo(config.detection.model_path)
    enabled_streams = [stream for stream in config.streams if stream.enabled]
    if not enabled_streams:
        raise RuntimeError("No enabled streams found in configs/default.json")
    cameras = {stream.id: _open_stream(stream) for stream in enabled_streams}
    frame_numbers = {stream.id: 0 for stream in enabled_streams}
    embedder = ClipEmbedder(config.embedding.model_name, config.embedding.pretrained, config.embedding.device)
    vectordb = EventVectorDB(config.vectordb.path, config.vectordb.collection)
    policies = {
        stream.id: TriggerPolicy(
            config.detection.classes,
            min_box_area=config.detection.min_box_area,
            cooldown_seconds=config.detection.cooldown_seconds,
        )
        for stream in enabled_streams
    }

    total_frames = 0
    print(f"edge_security_camera running with {len(enabled_streams)} stream(s). Press Ctrl+C to stop.")
    try:
        while True:
            for stream in enabled_streams:
                camera = cameras[stream.id]
                ok, frame = camera.read()
                if not ok:
                    print(f"stream read failed for {stream.id}; skipping this frame")
                    continue

                frame_numbers[stream.id] += 1
                total_frames += 1
                _process_frame(
                    frame,
                    frame_numbers[stream.id],
                    stream,
                    yolo,
                    embedder,
                    vectordb,
                    policies[stream.id],
                    metrics,
                    config.paths.crops,
                    config.detection.confidence,
                )

            if max_frames and total_frames >= max_frames:
                break
    except KeyboardInterrupt:
        print("stopped")
    finally:
        for camera in cameras.values():
            camera.release()
        print(metrics.summary())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Jetson edge security camera pipeline.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.config, args.max_frames)
