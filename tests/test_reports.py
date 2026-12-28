import csv
import subprocess
import sys
from pathlib import Path

import pytest

from charts import intervals, make_charts
from evaluate import evaluate, read_manual
from main import write_csv


def test_csv(tmp_path):
    path = tmp_path / "vehicles.csv"
    later = dict(id=1, type="car", direction="away", color="red", time_seconds=2)
    earlier = dict(later, id=2, time_seconds=1)
    write_csv(path, [later, earlier])
    with path.open() as file:
        assert list(csv.reader(file)) == [
            ["id", "type", "direction", "color", "time_seconds"],
            ["2", "car", "away", "red", "1"],
            ["1", "car", "away", "red", "2"],
        ]


def test_intervals():
    assert intervals([0, 10, 19.99], 21.52, 10) == (["0-10", "10-20", "20-21.52"], [1, 2, 0])
    assert intervals([], 20, 10) == (["0-10", "10-20"], [0, 0])
    assert intervals([21], 21.52, 10)[1] == [0, 0, 1]


def test_empty_charts(tmp_path):
    write_csv(tmp_path / "vehicles.csv", [])
    make_charts(tmp_path, 21.52, 10, ["car"])
    for name in ("vehicles_over_time", "types", "colors"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def template(tmp_path, body):
    path = tmp_path / "manual_count.csv"
    path.write_text("type,direction,manual_count\n" + body)
    return path


def test_evaluate(tmp_path, capsys):
    manual = template(tmp_path, "car,away,0\ncar,incoming,1\n")
    system = tmp_path / "vehicles.csv"
    system.write_text("type,direction\ncar,away\n")
    evaluate(manual, system, {"classes": ["car"], "directions": {"in": "away", "out": "incoming"}})
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split() == ["car", "away", "0", "1", "1"]
    assert lines[2].split() == ["car", "incoming", "1", "0", "-1"]
    assert lines[3].split() == ["Total", "1", "1", "0"]
    assert lines[4] == "Sum of absolute differences: 2"


def test_empty_template_exit(tmp_path):
    template(tmp_path, "car,away,\n")
    (tmp_path / "config.yaml").write_text("classes: [car]\ndirections: {in: away}\noutput_dir: output")
    script = Path(__file__).resolve().parents[1] / "evaluate.py"
    result = subprocess.run([sys.executable, script], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode != 0
    assert "Manual count incomplete" in result.stderr


@pytest.mark.parametrize("body, message", [
    ("car,away,-1", "integer"),
    ("car,away,1.5", "integer"),
    ("car,away,abc", "integer"),
    ("car,away,", "incomplete"),
    ("car,away,0\ncar,away,1", "Duplicate"),
    ("van,away,1", "Unknown"),
    ("car,left,1", "Unknown"),
    ("", "Missing"),
])
def test_invalid_template(tmp_path, body, message):
    with pytest.raises(ValueError, match=message):
        read_manual(template(tmp_path, body), [("car", "away")])
