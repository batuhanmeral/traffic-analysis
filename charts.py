import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import cv2
import yaml
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

BLUE = "#2a78d6"
SURFACE = "#fcfcfb"
PALETTE = {
    "white": "#ffffff", "black": "#222222", "gray": "#999999", "red": "#d54343",
    "blue": BLUE, "yellow": "#f6cd40", "green": "#27955a", "other": "#ba9ccf",
}


def intervals(times, duration, interval):
    if not 0 < interval < math.inf or not 0 < duration < math.inf:
        raise ValueError("Duration and interval must be positive")
    counts = [0] * math.ceil(duration / interval)
    labels = []
    for i in range(len(counts)):
        start = i * interval
        end = min((i + 1) * interval, duration)
        labels.append(f"{start:g}-{end:g}")
    for time in times:
        counts[int(time / interval)] += 1
    return labels, counts


def plot(path, title, labels, counts, *, horizontal=False, colors=None):
    fig = Figure(figsize=(8, 4.5), facecolor=SURFACE, layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#cfd4db")
    ax.set_axisbelow(True)
    axis = ax.xaxis if horizontal else ax.yaxis
    axis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(color="#e6e9ed")
    limit = max(1, max(counts, default=0) * 1.15)
    if horizontal:
        bars = ax.barh(labels, counts, color=colors or BLUE,
                       edgecolor="#888888" if colors else "none", linewidth=0.7)
        ax.invert_yaxis()
        ax.set_xlim(0, limit)
    else:
        bars = ax.bar(labels, counts, color=BLUE, width=0.7)
        ax.set_ylim(0, limit)
        ax.set_xlabel("Time (seconds)")
    ax.bar_label(bars, padding=4)
    fig.savefig(path, dpi=150)


def make_charts(output, duration, interval, classes):
    with (output / "vehicles.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    labels, counts = intervals([float(r["time_seconds"]) for r in rows], duration, interval)
    plot(output / "vehicles_over_time.png", "Vehicles over time", labels, counts)
    types = Counter(r["type"] for r in rows)
    colors = Counter(r["color"] for r in rows)
    plot(output / "types.png", "Vehicles by type", classes,
         [types[name] for name in classes], horizontal=True)
    plot(output / "colors.png", "Vehicles by color", list(PALETTE),
         [colors[name] for name in PALETTE], horizontal=True, colors=list(PALETTE.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", type=Path)
    try:
        config = yaml.safe_load(parser.parse_args().config.read_text())
        video = cv2.VideoCapture(config["video"])
        fps = video.get(cv2.CAP_PROP_FPS)
        frames = video.get(cv2.CAP_PROP_FRAME_COUNT)
        video.release()
        if fps <= 0 or frames <= 0:
            raise ValueError("Cannot read video duration")
        make_charts(Path(config["output_dir"]), frames / fps,
                    config["chart_interval_seconds"], config["classes"])
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError, cv2.error) as error:
        raise SystemExit(f"Cannot create charts: {error}")
