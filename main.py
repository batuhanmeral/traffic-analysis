import argparse
import csv
from collections import Counter
from itertools import count
from pathlib import Path

import cv2
import supervision as sv
import torch
import yaml
from supervision.assets import download_assets
from ultralytics import YOLO

from charts import make_charts
from counter import VehicleCounter


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping")
    for key in ("video", "model", "tracker", "device", "output_dir"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"Expected a non-empty string for {key}")
    for key in ("output_width", "image_size"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"Expected a positive integer for {key}")
    if not 0 <= config["confidence"] <= 1:
        raise ValueError("Confidence must be between 0 and 1")
    if not 0 < config["chart_interval_seconds"] < float("inf"):
        raise ValueError("Chart interval must be positive")
    if not isinstance(config["classes"], list) or not config["classes"]:
        raise ValueError("Expected a non-empty list of classes")
    directions = config["directions"]
    if set(directions) != {"in", "out"} or len(set(directions.values())) != 2:
        raise ValueError("Expected distinct direction names for in and out")
    line = config["line"]
    if type(line["min_frames"]) is not int or line["min_frames"] < 1:
        raise ValueError("min_frames must be a positive integer")
    if line["start"] == line["end"]:
        raise ValueError("Line endpoints must be different")


def check_line(line, width, height):
    for x, y in (line["start"], line["end"]):
        if not (0 <= x <= width and 0 <= y <= height):
            raise ValueError(f"Line point ({x}, {y}) is outside the {width}x{height} video")


def remove_old_results(output):
    # A failed run must not leave old counts that evaluate.py would accept.
    for name in ("annotated.mp4", "line_preview.png", "vehicles.csv",
                 "vehicles_over_time.png", "types.png", "colors.png"):
        (output / name).unlink(missing_ok=True)


def open_video(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        download_assets(path.name, directory=path.parent)
    video = cv2.VideoCapture(str(path))
    if not video.isOpened() or video.get(cv2.CAP_PROP_FPS) <= 0:
        raise ValueError(f"Cannot open video or read frame rate: {path}")
    return video


def track(video, config):
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = YOLO(config["model"])
    ids = {name: index for index, name in model.names.items()}
    classes = [ids[name] for name in config["classes"]]
    # Read until the end: the frame count in the file header can be wrong.
    for index in count():
        ok, frame = video.read()
        if not ok:
            if index == 0:
                raise ValueError("Video has no readable frames")
            return
        result = model.track(
            frame, persist=True, tracker=config["tracker"], device=device,
            classes=classes, imgsz=config["image_size"], conf=config["confidence"],
            agnostic_nms=True,  # one box per vehicle, not one per class
            verbose=False,
        )[0]
        detections = sv.Detections.from_ultralytics(result)
        if detections.tracker_id is None:
            detections = sv.Detections.empty()
        yield index, frame, detections


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, ["id", "type", "direction", "color", "time_seconds"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["time_seconds"]))


def draw_panel(frame, counter, classes):
    counts = Counter((r["type"], r["direction"]) for r in counter.rows())
    directions = list(counter.directions.values())
    cv2.rectangle(frame, (16, 16), (492, 84 + len(classes) * 32), (35, 29, 23), -1)
    for row, name in enumerate(["Type", *classes, "Total"]):
        if row == 0:
            values = [*directions, "Total"]
        elif name == "Total":
            values = [sum(counts[t, d] for t in classes) for d in directions]
        else:
            values = [counts[name, d] for d in directions]
        if row:
            values.append(sum(values))
        for x, text in zip([30, 200, 296, 416], [name, *values]):
            cv2.putText(frame, str(text), (x, 44 + row * 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.68, (255, 255, 255), 2, cv2.LINE_AA)


def render(video, config, output, counter):
    width = config["output_width"]
    scale = width / video.get(cv2.CAP_PROP_FRAME_WIDTH)
    size = (width, round(video.get(cv2.CAP_PROP_FRAME_HEIGHT) * scale))
    sink = cv2.VideoWriter(str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                           counter.fps, size)
    if not sink.isOpened():
        raise ValueError("Cannot open annotated.mp4 for writing")
    boxes = sv.BoxAnnotator(color=sv.Color.from_hex("#15d8ae"))
    labels = sv.LabelAnnotator(color=sv.Color.from_hex("#133555"), text_padding=5)
    traces = sv.TraceAnnotator(position=sv.Position.BOTTOM_CENTER)
    line = config["line"]
    points = [tuple(round(v * scale) for v in line[key]) for key in ("start", "end")]
    try:
        for index, frame, detections in track(video, config):
            counter.update(detections, index, frame)
            scene = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            cv2.line(scene, *points, (0, 215, 255), 4, cv2.LINE_AA)
            if index == 0 and not cv2.imwrite(str(output / "line_preview.png"), scene):
                raise OSError("Cannot save line preview")
            if len(detections):
                detections.xyxy *= scale
                names = [
                    f"#{key} {counter.vehicle_type(key)} {counter.vehicle_color(key)}"
                    for key in detections.tracker_id
                ]
                traces.annotate(scene, detections)
                boxes.annotate(scene, detections)
                labels.annotate(scene, detections, labels=names)
            draw_panel(scene, counter, config["classes"])
            sink.write(scene)
    finally:
        sink.release()
    return index + 1


def run(config):
    validate_config(config)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    video = open_video(config["video"])
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        check_line(config["line"], int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
                   int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        remove_old_results(output)
        counter = VehicleCounter(config["line"], config["directions"], fps)
        frames = render(video, config, output, counter)
    finally:
        video.release()
    write_csv(output / "vehicles.csv", counter.rows())
    make_charts(output, frames / fps, config["chart_interval_seconds"], config["classes"])
    totals = Counter(r["direction"] for r in counter.rows())
    print(f"{frames} frames, {sum(totals.values())} vehicles")
    for direction in counter.directions.values():
        print(f"{direction}: {totals[direction]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", type=Path)
    try:
        run(yaml.safe_load(parser.parse_args().config.read_text()))
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError, cv2.error) as error:
        raise SystemExit(f"Cannot analyze video. Check config and input files: {error}")
