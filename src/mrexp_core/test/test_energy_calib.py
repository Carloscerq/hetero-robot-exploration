"""tools/energy-calib.py's fit half: no ROS needed."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

pytest.importorskip("scipy")

REPO = Path(__file__).resolve().parents[3]
TOOL = REPO / "tools" / "energy-calib.py"


@pytest.fixture(scope="module")
def calib():
    spec = importlib.util.spec_from_file_location("energy_calib", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(e_r, e_th, p_w):
    phases = [(30, 0, 0), (12, 6, 0.3), (20, 8, 0.2), (13, 0, 6.3),
              (40, 3, 0.1), (25, 7, 4.0), (10, 0, 3.1)]
    return [dict(robot="r", phase=i, kind="k", param="", duration_s=t, distance_m=d,
                 turn_rad=th, energy_wh=e_r * d + e_th * th + p_w * t / 3600.0,
                 mech_wh=0, ok=1)
            for i, (t, d, th) in enumerate(phases)]


def test_turn_model_recovers_exact_coefficients(calib) -> None:
    rows = _rows(0.01, 0.004, 60.0)
    coef, pred = calib.fit_rows(rows, calib.MODELS["turn"])
    assert coef == pytest.approx([0.01, 0.004, 60.0 / 3600.0], rel=1e-6)
    assert max(abs(e) for e in calib.loo_errors(rows, calib.MODELS["turn"])) < 1e-6


def test_linear_model_misses_turn_energy(calib) -> None:
    """The point of the turn variant: with real turn cost, linear errs on spins."""
    rows = _rows(0.01, 0.004, 60.0)
    _, pred = calib.fit_rows(rows, calib.MODELS["linear"])
    spin = rows[3]
    assert pred[3] < float(spin["energy_wh"])


def test_apply_rewrites_only_the_three_lines(calib, tmp_path, monkeypatch) -> None:
    fleet = tmp_path / "configs" / "fleet"
    fleet.mkdir(parents=True)
    shutil.copy(REPO / "configs" / "fleet" / "husky.yaml", fleet / "husky.yaml")
    before = (fleet / "husky.yaml").read_text().splitlines()
    monkeypatch.setattr(calib, "REPO", tmp_path)
    calib.apply_fit("husky", 0.0123, 61.5)
    after = (fleet / "husky.yaml").read_text().splitlines()
    changed = [b for a, b in zip(before, after) if a != b]
    assert len(before) == len(after)
    # Only the three keys may change (energy_calibrated may already be true).
    assert changed and all(
        b.startswith(("energy_per_m:", "idle_power:", "energy_calibrated:")) for b in changed
    )
    text = "\n".join(after)
    assert "energy_per_m: 0.0123 " in text
    assert "idle_power: 61.5 " in text
    assert "energy_calibrated: true " in text


def test_mission_windows_difference_the_cumulative_series(calib, tmp_path) -> None:
    import csv

    with open(tmp_path / "energy.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sim_s", "robot", "model_wh", "measured_wh",
                                           "distance_m", "calibrated"])
        w.writeheader()
        for k in range(61):                      # 60 s at 1 Hz, 0.5 m/s, 36 W
            w.writerow(dict(sim_s=k, robot="r", model_wh=0, measured_wh=k * 0.01,
                            distance_m=k * 0.5, calibrated=1))
            w.writerow(dict(sim_s=k, robot="other", model_wh=0, measured_wh=99,
                            distance_m=99, calibrated=1))
    ws = calib.mission_windows(str(tmp_path), "r", 10.0, 60.0, window_s=20.0)
    assert [round(x["duration_s"]) for x in ws] == [20, 20, 10]
    assert sum(x["distance_m"] for x in ws) == pytest.approx(25.0)
    assert sum(x["energy_wh"] for x in ws) == pytest.approx(0.5)
