import json
from pathlib import Path
from unittest.mock import patch

from telco.monitor import Monitor, plot, sample


def test_sample() -> None:
    with (
        patch("telco.monitor.check_output", return_value="0, 40, 1000, 23\n1, 41, 5000, 98\n"),
        patch("telco.monitor.which", return_value="nvidia-smi"),
    ):
        tick = sample(0.5)
        assert tick["gpu0_mib"] == 1000
        assert tick["gpu1_pct"] == 98
        assert tick["gpu1_c"] == 41
        assert tick["seconds"] == 0.5
        assert tick["disk_gib"] > 0
        assert tick["ram_gib"] > 0
        assert tick["cpu_pct"] >= 0


def test_monitor(tmp_path: Path) -> None:
    with Monitor(tmp_path):
        pass
    readings = (tmp_path / "hardware.jsonl").read_text().splitlines()
    assert len(readings) >= 2
    assert json.loads(readings[0])["seconds"] < json.loads(readings[-1])["seconds"]
    plot(tmp_path, [120, 100], [0.2, 0.3])
    assert (tmp_path / "performance.png").read_bytes().startswith(b"\x89PNG")
