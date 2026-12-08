"""One test per violable constraint, good and bad solutions.

Some violations can't be built through ``Solution``'s API, so the bad cases
reach into its internals.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mrexp_core import validate as V
from mrexp_core.solution import Route, Solution


def test_a_good_solution_is_clean(tiny) -> None:
    sol = Solution(tiny, {"husky": [0, 1, 2], "turtlebot": [5, 6]})
    report = V.validate(sol)
    assert report.ok and not report.violations
    assert bool(report)
    report.raise_if_invalid()


def test_an_empty_solution_is_clean(tiny) -> None:
    """Everything postponed is legal (C1 via ``z_h``), not a violation."""
    assert V.validate(Solution(tiny)).ok


def test_assignment_catches_a_subarea_served_twice(tiny) -> None:
    sol = Solution(tiny, {"husky": [3]})
    sol.routes["turtlebot"].stops.append(3)  # C1 broken behind the API's back

    violations = list(V.assignment(sol, V.TOL))
    assert [v.code for v in violations] == ["assignment"]
    assert violations[0].subarea == tiny.subareas[3].id
    assert "2 robots" in violations[0].detail


def test_assignment_catches_a_subarea_neither_served_nor_postponed(tiny) -> None:
    sol = Solution(tiny, {"husky": [4]})
    sol._owner[2] = "husky"  # claimed, but on no route: lost work

    codes = [v.code for v in V.assignment(sol, V.TOL)]
    assert codes == ["assignment"]


def test_accessibility_catches_a_robot_where_it_cannot_go(tiny) -> None:
    blocked = tiny.a.copy()
    blocked[tiny.robot_index("husky"), 1] = False
    sol = Solution(replace(tiny, a=blocked))
    sol.routes["husky"].stops.append(1)  # can_insert would have refused

    violations = list(V.accessibility(sol, V.TOL))
    assert [v.code for v in violations] == ["accessibility"]
    assert violations[0].robot == "husky"
    assert V.validate(sol).codes >= {"accessibility"}


def test_arcs_catch_a_route_using_an_arc_outside_a_r(tiny) -> None:
    """An ``inf`` distance is an arc the robot has no path for: undriveable."""
    d = tiny.d.copy()
    r = tiny.robot_index("husky")
    node = tiny.node_of_subarea[tiny.subareas[2].id]
    d[r, tiny.origin_node["husky"], node] = np.inf
    sol = Solution(replace(tiny, d=d))
    sol.routes["husky"].stops.append(2)

    codes = [v.code for v in V.arcs_match_assignment(sol, V.TOL)]
    assert codes == ["arcs_match_assignment"]


def test_arcs_catch_the_same_subarea_twice_on_one_route(tiny) -> None:
    sol = Solution(tiny, {"husky": [1]})
    sol.routes["husky"].stops.append(1)

    details = [v.detail for v in V.arcs_match_assignment(sol, V.TOL)]
    assert "visited twice on the same route" in details


def test_route_structure_catches_a_missing_and_a_foreign_route(tiny) -> None:
    sol = Solution(tiny, {"husky": [0]})
    del sol.routes["turtlebot"]
    violations = list(V.route_structure(sol, V.TOL))
    assert [v.robot for v in violations] == ["turtlebot"]

    sol = Solution(tiny)
    sol.routes["ghost"] = Route("ghost", 0)
    assert "not a robot of this instance" in [
        v.detail for v in V.route_structure(sol, V.TOL)
    ]


def test_route_structure_catches_a_stop_from_another_instance(tiny) -> None:
    sol = Solution(tiny)
    sol.routes["husky"].stops.append(tiny.n_subareas + 5)
    assert [v.code for v in V.route_structure(sol, V.TOL)] == ["route_structure"]


def test_connectivity_catches_a_repeated_node(tiny) -> None:
    """C5's residue after a reconstruction; the subtour itself is caught by
    ``Solution.from_arcs``, which cannot represent one."""
    sol = Solution(tiny, {"husky": [2]})
    sol.routes["husky"].stops.append(2)
    assert [v.code for v in V.connectivity(sol, V.TOL)] == ["connectivity"]


def test_makespan_catches_a_t_a_solver_got_wrong(tiny) -> None:
    """C6 is only checkable against a *claimed* ``T`` -- a MILP's variable."""
    sol = Solution(tiny, {"husky": [0, 1]})
    assert not list(V.makespan(sol, V.TOL))  # nothing claimed, nothing to check

    sol.reported_makespan = sol.makespan * 0.5  # the missing T >= c_r signature
    violations = list(V.makespan(sol, V.TOL))
    assert [v.code for v in violations] == ["makespan"]
    assert "below the slowest route" in violations[0].detail

    sol.reported_makespan = sol.makespan + 100.0  # claimed slower than any route
    assert "exceeds every route" in next(iter(V.makespan(sol, V.TOL))).detail

    sol.reported_makespan = sol.makespan
    assert not list(V.makespan(sol, V.TOL))


def test_energy_catches_a_route_over_its_budget(tiny) -> None:
    """C7 with the reserve already inside the budget."""
    sol = Solution(tiny, {"husky": [0, 1, 2, 3]})
    assert not list(V.energy(sol, V.TOL))

    needed = sol.routes["husky"].energy
    tight = Solution(
        replace(tiny, budget=np.full(tiny.n_robots, needed / 2)),
        {"husky": [0, 1, 2, 3]},
    )
    violations = list(V.energy(tight, V.TOL))
    assert [v.code for v in violations] == ["energy"]
    assert violations[0].robot == "husky"
    with pytest.raises(ValueError, match="budget"):
        V.validate(tight).raise_if_invalid()


def test_costs_consistent_catches_a_mis_costed_route(tiny) -> None:
    """A good-looking objective on a mis-costed solution."""
    sol = Solution(tiny, {"husky": [0, 1]})
    assert not list(V.costs_consistent(sol))

    sol.routes["husky"].energy -= 50.0  # looks cheaper than it is
    violations = list(V.costs_consistent(sol))
    assert [v.code for v in violations] == ["costs_consistent"]
    assert "cached energy" in violations[0].detail


def test_every_predicate_is_wired_into_validate(tiny) -> None:
    """A predicate nobody calls is a constraint nobody checks."""
    assert len(V.PREDICATES) == 8
    names = {p.__name__ for p in V.PREDICATES}
    assert names == {
        "assignment",
        "accessibility",
        "arcs_match_assignment",
        "route_structure",
        "connectivity",
        "makespan",
        "energy",
        "costs_consistent",
    }


def test_validate_reports_every_broken_constraint_at_once(tiny) -> None:
    blocked = tiny.a.copy()
    blocked[:, 1] = False
    sol = Solution(
        replace(tiny, a=blocked, budget=np.zeros(tiny.n_robots)), {"husky": [0]}
    )
    sol.routes["husky"].stops.append(1)
    sol.routes["turtlebot"].stops.append(1)
    sol.routes["husky"].time += 1000.0

    codes = V.validate(sol).codes
    assert {"assignment", "accessibility", "energy", "costs_consistent"} <= codes
    assert not V.validate(sol).ok
