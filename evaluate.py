import argparse
import csv
from collections import Counter
from itertools import product
from pathlib import Path

import yaml


def read_manual(path, expected):
    manual = {}
    empty = []
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["type", "direction", "manual_count"]:
            raise ValueError("Expected header: type,direction,manual_count")
        for row in reader:
            key = row["type"], row["direction"]
            if key not in expected:
                raise ValueError(f"Unknown type or direction: {key}")
            if key in manual:
                raise ValueError(f"Duplicate row: {key}")
            if None in row or row["manual_count"] is None:
                raise ValueError(f"Malformed row: {key}")
            value = row["manual_count"].strip()
            if not value:
                empty.append(key)
                manual[key] = None
            elif value.isdecimal():
                manual[key] = int(value)
            else:
                raise ValueError(f"Expected a non-negative integer for {key}")
    missing = set(expected) - manual.keys()
    if missing:
        raise ValueError(f"Missing rows: {sorted(missing)}")
    if empty:
        raise ValueError(f"Manual count incomplete. Fill {len(empty)} empty cells in {path}.")
    return manual


def evaluate(manual_path, system_path, config):
    pairs = list(product(config["classes"], config["directions"].values()))
    manual = read_manual(manual_path, pairs)
    system = Counter()
    with system_path.open(newline="") as file:
        reader = csv.DictReader(file)
        if not {"type", "direction"}.issubset(reader.fieldnames or []):
            raise ValueError("Missing system type or direction column")
        for row in reader:
            key = row["type"], row["direction"]
            if key not in manual:
                raise ValueError(f"Unknown system type or direction: {key}")
            system[key] += 1

    print(f"{'Type':12} {'Direction':12} {'Manual':>7} {'System':>7} {'System - manual':>16}")
    absolute = 0
    for key in pairs:
        difference = system[key] - manual[key]
        absolute += abs(difference)
        print(f"{key[0]:12} {key[1]:12} {manual[key]:7} {system[key]:7} {difference:16}")
    actual = sum(manual.values())
    detected = sum(system.values())
    print(f"{'Total':25} {actual:7} {detected:7} {detected - actual:16}")
    print(f"Sum of absolute differences: {absolute}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", type=Path)
    try:
        config = yaml.safe_load(parser.parse_args().config.read_text())
        evaluate(Path("manual_count.csv"), Path(config["output_dir"]) / "vehicles.csv", config)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        raise SystemExit(f"Cannot evaluate: {error}")
