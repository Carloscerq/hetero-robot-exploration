"""The parts of ``tools/closed-loop-check.py`` that need no simulator,
including the CSV header/body agreement.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("rclpy", reason="the tool imports rclpy at module level")
pytest.importorskip("mrexp_msgs", reason="needs a colcon build of mrexp_msgs")

TOOL = Path(__file__).resolve().parents[3] / "tools" / "closed-loop-check.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("closed_loop_check", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules["closed_loop_check"] = module
    spec.loader.exec_module(module)
    return module


def test_the_columns_are_unique_and_named_in_units(tool):
    assert len(set(tool.CSV_FIELDS)) == len(tool.CSV_FIELDS)
    # Every measured quantity carries its unit, so a column cannot be read as
    # the wrong one. Counts, ids and free text are exempt.
    exempt = {
        "stamp", "tag", "world", "fleet", "robot", "spec", "rtf", "map_source",
        "solver", "seed", "n_robots", "n_subareas", "n_nodes",
        "plan_iterations", "plan_objective", "plan_status", "deadline_hit",
        "served", "postponed", "stops_planned", "stops_completed",
        "subareas_done", "returned_to_base", "recharge_trips", "modes_visited",
        "charge_observed", "reserve_return", "nav2_aborts", "nav2_recoveries",
        "coverage_truth", "coverage_slam", "final_mode", "verdict",
        "budget_factor", "distance_error_pct", "energy_error_pct",
        "time_error_pct",
    }
    missing = [
        name
        for name in tool.CSV_FIELDS
        if name not in exempt and not name.endswith(("_s", "_m", "_wh", "_pct"))
    ]
    assert not missing, f"columns with no unit in the name: {missing}"


def test_the_planned_vs_actual_columns_exist_in_all_three_pairs(tool):
    """These columns are required for energy calibration."""
    for quantity in ("distance", "energy"):
        assert f"planned_{quantity}_m" in tool.CSV_FIELDS or (
            f"planned_{quantity}_wh" in tool.CSV_FIELDS
        )
        assert f"{quantity}_error_pct" in tool.CSV_FIELDS
    assert "planned_route_time_s" in tool.CSV_FIELDS
    assert "actual_route_time_s" in tool.CSV_FIELDS
    assert "time_error_pct" in tool.CSV_FIELDS
    # The reserve invariant: must never go negative.
    assert "min_energy_margin_wh" in tool.CSV_FIELDS


@pytest.mark.parametrize(
    "planned,actual,expected",
    [(10.0, 12.0, 20.0), (10.0, 8.0, -20.0), (10.0, 10.0, 0.0), (0.0, 5.0, "")],
)
def test_percent_error_handles_a_zero_prediction(tool, planned, actual, expected):
    assert tool._pct(planned, actual) == expected


def test_a_narrower_csv_is_widened_by_name(tool, tmp_path):
    path = tmp_path / "rows.csv"
    narrow = ["world", "robot", "verdict"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=narrow)
        writer.writeheader()
        writer.writerow({"world": "world_a", "robot": "husky", "verdict": "ok"})

    tool._migrate_csv(str(path))

    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0]) == tool.CSV_FIELDS
    # Migrated by name, so the old values keep their meaning...
    assert rows[0]["world"] == "world_a"
    assert rows[0]["robot"] == "husky"
    assert rows[0]["verdict"] == "ok"
    # ...and a column that run did not measure is empty, which is the truth.
    assert rows[0]["actual_distance_m"] == ""


def test_appending_a_wide_row_to_a_narrow_file_keeps_the_header_honest(
    tool, tmp_path
):
    path = tmp_path / "rows.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["world", "robot", "verdict"])
        writer.writeheader()
        writer.writerow({"world": "world_a", "robot": "husky", "verdict": "ok"})

    tool._append_csv(
        str(path),
        [{name: "" for name in tool.CSV_FIELDS} | {"robot": "turtlebot"}],
    )

    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0]) == tool.CSV_FIELDS
    assert [r["robot"] for r in rows] == ["husky", "turtlebot"]


def test_a_foreign_csv_is_refused_rather_than_guessed(tool, tmp_path):
    path = tmp_path / "someone_elses.csv"
    path.write_text("world,robot,some_other_tools_column\nworld_a,husky,7\n")
    with pytest.raises(SystemExit) as excinfo:
        tool._migrate_csv(str(path))
    assert "some_other_tools_column" in str(excinfo.value)


def test_a_new_file_gets_exactly_one_header(tool, tmp_path):
    path = tmp_path / "fresh.csv"
    row = {name: "" for name in tool.CSV_FIELDS}
    tool._append_csv(str(path), [row])
    tool._append_csv(str(path), [row])

    text = path.read_text()
    assert text.count("verdict") == 1, "a second header was written"
    with open(path, newline="", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 2


def test_every_verdict_names_what_went_wrong(tool):
    """A verdict a reader cannot act on is a wasted run."""
    import inspect

    source = inspect.getsource(tool._verdict)
    for phrase in (
        "NO SIM CLOCK",
        "CLOCK STALLED",
        "NAV2 NOT READY",
        "NO ROBOT STATE",
        "READINESS TIMED OUT",
        "SOLVE RAISED",
        "NO PLAN PUBLISHED",
        "PLAN INVALID",
        "DEPLETED",
        "ROUTE BLOCKED",
        "ROBOT DID NOT MOVE",
        "DID NOT RETURN TO BASE",
        "CHARGE CYCLE NOT OBSERVED",
        "CLOCK WENT BACKWARDS",
        "TIMEOUT",
    ):
        assert phrase in source, f"the verdict vocabulary lost {phrase}"


def test_a_forced_drain_is_not_an_energy_invariant_violation(tool):
    """A forced drain puts a robot below sigma_r on purpose; only undrained robots
    are checked against the reserve.
    """
    import inspect

    source = inspect.getsource(tool._verdict)
    assert "args.force_drain" in source, (
        "the energy-margin verdict must exempt the robots the run drained"
    )
    marker = source.index("ENERGY MARGIN WENT NEGATIVE")
    window = source[max(0, marker - 700) : marker]
    assert "force_drain" in window, (
        "the exemption has to be on the margin check itself, not elsewhere"
    )


def test_the_sim_span_is_measured_from_the_samples_not_one_endpoint(tool):
    """A clock that jumps back must not read as a clock that never moved."""
    import inspect

    source = inspect.getsource(tool.ClosedLoopCheck)
    assert "_sim_hi" in source and "_sim_lo" in source
    assert "_clock_back" in source
