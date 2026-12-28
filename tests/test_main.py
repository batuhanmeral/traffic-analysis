import cv2
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

import main

NAMES = {0: "car"}


class FakeModel:
    def __init__(self, path):
        self.names = NAMES

    def track(self, frame, **options):
        return [Results(frame, path="", names=NAMES, boxes=torch.zeros((0, 6)))]


class FakeVideo:
    """Reports more frames than it can deliver, like some real files."""

    def __init__(self, frames):
        self.frames = [np.zeros((40, 60, 3), np.uint8)] * frames

    def get(self, prop):
        return 99

    def read(self):
        return (True, self.frames.pop()) if self.frames else (False, None)


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "YOLO", FakeModel)
    path = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    for _ in range(5):
        writer.write(np.zeros((360, 640, 3), np.uint8))
    writer.release()
    return {
        "video": str(path), "model": "fake.pt", "output_dir": str(tmp_path / "output"),
        "output_width": 640, "device": "cpu", "image_size": 64, "confidence": 0.1,
        "tracker": "bytetrack.yaml", "classes": ["car"],
        "line": {"start": [0, 200], "end": [640, 200], "min_frames": 2},
        "directions": {"in": "away", "out": "incoming"}, "chart_interval_seconds": 10,
    }


def test_track_stops_at_last_readable_frame(config):
    assert [index for index, _, _ in main.track(FakeVideo(3), config)] == [0, 1, 2]
    with pytest.raises(ValueError, match="no readable frames"):
        list(main.track(FakeVideo(0), config))


def test_run_without_vehicles(config, tmp_path, capsys):
    main.run(config)
    assert "5 frames, 0 vehicles" in capsys.readouterr().out
    assert (tmp_path / "output/vehicles.csv").read_text().splitlines() == [
        "id,type,direction,color,time_seconds"
    ]
    assert (tmp_path / "output/annotated.mp4").stat().st_size > 0


def test_failed_run_removes_old_results(config, tmp_path):
    main.run(config)
    config["classes"] = ["unknown"]
    with pytest.raises(KeyError):
        main.run(config)
    assert not (tmp_path / "output/vehicles.csv").exists()


def test_line_must_fit_the_video(config):
    config["line"]["start"] = [0, 1344]
    with pytest.raises(ValueError, match="outside the 640x360 video"):
        main.run(config)
