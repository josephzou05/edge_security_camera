from src.triggers import Detection, TriggerPolicy


def test_trigger_accepts_allowed_large_detection_then_cools_down() -> None:
    policy = TriggerPolicy(["person"], min_box_area=100, cooldown_seconds=5)
    detection = Detection("person", 0.9, (0, 0, 20, 20))

    assert policy.should_store(detection, now=100.0) == (True, "new_or_cooled_down")
    assert policy.should_store(detection, now=101.0) == (False, "cooldown")
    assert policy.should_store(detection, now=106.0) == (True, "new_or_cooled_down")


def test_trigger_rejects_filtered_or_small_detection() -> None:
    policy = TriggerPolicy(["person"], min_box_area=100, cooldown_seconds=5)

    assert policy.should_store(Detection("cat", 0.9, (0, 0, 20, 20)), now=100.0) == (False, "class_filtered")
    assert policy.should_store(Detection("person", 0.9, (0, 0, 5, 5)), now=100.0) == (False, "too_small")

