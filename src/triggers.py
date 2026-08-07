from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class Detection:
    label: str
    confidence: float
    xyxy: tuple[int, int, int, int]

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.xyxy
        return max(0, x2 - x1) * max(0, y2 - y1)


class TriggerPolicy:
    def __init__(
        self,
        allowed_classes: list[str],
        min_box_area: int = 2500,
        cooldown_seconds: float = 5.0,
    ) -> None:
        self.allowed_classes = set(allowed_classes)
        self.min_box_area = min_box_area
        self.cooldown_seconds = cooldown_seconds
        self.last_seen: dict[str, float] = {}

    def should_store(self, detection: Detection, now: float | None = None) -> tuple[bool, str]:
        now = now or time.time()
        if detection.label not in self.allowed_classes:
            return False, "class_filtered"
        if detection.area < self.min_box_area:
            return False, "too_small"

        key = detection.label
        previous = self.last_seen.get(key)
        if previous is not None and now - previous < self.cooldown_seconds:
            return False, "cooldown"

        self.last_seen[key] = now
        return True, "new_or_cooled_down"

