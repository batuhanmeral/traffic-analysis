import cv2
import numpy as np
import pytest
import supervision as sv

from color import classify
from counter import VehicleCounter


@pytest.mark.parametrize("hsv, expected", [
    ((0, 0, 255), "white"),
    ((0, 0, 0), "black"),
    ((0, 0, 128), "gray"),
    ((110, 55, 140), "gray"),
    ((110, 45, 230), "white"),
    ((0, 255, 255), "red"),
    ((179, 255, 255), "red"),
    ((120, 255, 255), "blue"),
    ((30, 255, 255), "yellow"),
    ((60, 255, 255), "green"),
    ((150, 255, 255), "other"),
])
def test_color(hsv, expected):
    frame = cv2.cvtColor(np.full((80, 80, 3), hsv, np.uint8), cv2.COLOR_HSV2BGR)
    assert classify(frame, [0, 0, 80, 80]) == expected


def test_crop_limits():
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[:, :40] = 255
    assert classify(frame, [0, 0, 8, 8]) is None
    assert classify(frame, [-100, 0, -10, 80]) is None
    assert classify(frame, [-40, 0, 50, 80]) == "white"


@pytest.fixture
def counter():
    line = {"start": [0, 80], "end": [150, 80], "min_frames": 2}
    return VehicleCounter(line, {"in": "away", "out": "incoming"}, 25)


def observe(counter, index, bottom, name="car", color=255):
    frame = np.full((150, 150, 3), color, np.uint8)
    detections = sv.Detections(
        xyxy=np.array([[10, 10, 80, bottom]], dtype=float),
        tracker_id=np.array([42]),
        data={"class_name": np.array([name])},
    )
    counter.update(detections, index, frame)


@pytest.mark.parametrize("first, second, direction", [(90, 70, "away"), (70, 90, "incoming")])
def test_confirm_and_cross_back(counter, first, second, direction):
    for index, bottom in enumerate([first, second, second, first, first]):
        observe(counter, index, bottom)
    assert list(counter.rows()) == [
        dict(id=42, type="car", direction=direction, color="white", time_seconds=2 / 25)
    ]


def test_jitter(counter):
    for index, bottom in enumerate([79, 81, 79, 81, 79]):
        observe(counter, index, bottom)
    assert not list(counter.rows())


def test_votes_continue_after_crossing(counter):
    observe(counter, 0, 90)
    observe(counter, 1, 70)
    for index in range(2, 5):
        observe(counter, index, 70, "truck", 0)
        if index == 2:
            assert next(counter.rows())["type"] == "car"
    row = next(counter.rows())
    assert (row["type"], row["color"]) == ("truck", "black")
