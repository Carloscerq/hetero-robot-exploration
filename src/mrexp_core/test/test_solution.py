"""Routes and the O(1) delta algebra."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mrexp_core.solution import Delta, Solution
from mrexp_core.validate import validate


def test_an_empty_route_still_drives_home(tiny) -> None:
    """A robot with nothing to do takes the arc origin -> base."""
    sol = Solution(tiny)
    for rid, route in sol.routes.items():
        spec = tiny.spec(rid)
        d = float(tiny.d[route.index, tiny.origin_node[rid], tiny.base_node])
        assert route.distance == pytest.approx(d)
        assert route.time == pytest.approx(d / spec.model_speed)
        # Driving also draws idle power (RobotSpec.travel_energy_per_m).
        assert route.energy == pytest.approx(spec.travel_energy_per_m * d)
    assert sol.postponed == set(range(tiny.n_subareas))


def test_insertion_delta_is_exactly_the_cost_change(tiny) -> None:
    sol = Solution(tiny)
    route = sol.routes["husky"]
    before = (route.time, route.energy, route.distance)

    delta = sol.insertion_delta("husky", 3)
    applied = sol.insert("husky", 3)

    assert applied == delta
    assert route.time == pytest.approx(before[0] + delta.time)
    assert route.energy == pytest.approx(before[1] + delta.energy)
    assert route.distance == pytest.approx(before[2] + delta.distance)
    assert sol.drift() < 1e-9


def test_removal_undoes_an_insertion(tiny) -> None:
    sol = Solution(tiny)
    before = sol.routes["husky"].time
    sol.insert("husky", 4)
    sol.remove(4)
    assert sol.routes["husky"].time == pytest.approx(before)
    assert sol.drift() < 1e-9
    assert 4 in sol.postponed


def test_delta_evaluation_matches_full_recompute_under_random_moves(tiny) -> None:
    """400 random moves, drift checked after each."""
    rng = np.random.default_rng(11)
    sol = Solution(tiny)
    robots = list(sol.routes)

    for _ in range(400):
        rid = robots[int(rng.integers(len(robots)))]
        route = sol.routes[rid]
        choice = rng.random()

        if choice < 0.45:
            free = sorted(sol.postponed)
            if free:
                h = free[int(rng.integers(len(free)))]
                if tiny.a[route.index, h]:
                    sol.insert(rid, h, int(rng.integers(len(route.stops) + 1)))
        elif choice < 0.8:
            if route.stops:
                sol.remove_at(rid, int(rng.integers(len(route.stops))))
        else:
            if len(route.stops) >= 2:
                i = int(rng.integers(len(route.stops) - 1))
                j = int(rng.integers(i + 1, len(route.stops)))
                sol.reverse(rid, i, j)

        assert sol.drift() < 1e-9

    assert validate(sol).ok


def test_reversal_delta_is_the_2_opt_move(tiny) -> None:
    """Correct only because the distance matrix is symmetric by contract."""
    sol = Solution(tiny)
    for h in (1, 2, 3, 4):
        sol.insert("husky", h)
    route = sol.routes["husky"]
    before = route.distance

    delta = sol.reverse("husky", 1, 3)

    assert route.stops == [1, 4, 3, 2]
    assert route.distance == pytest.approx(before + delta.distance)
    assert sol.drift() < 1e-9


def test_reversing_a_single_stop_costs_nothing(tiny) -> None:
    """To float precision, not to the bit: ``(a + b) - a - b`` is why
    :meth:`Solution.drift` and :meth:`Solution.resync` exist at all."""
    sol = Solution(tiny)
    sol.insert("husky", 2)
    delta = sol.reversal_delta("husky", 0, 0)

    assert delta.time == pytest.approx(0.0, abs=1e-12)
    assert delta.energy == pytest.approx(0.0, abs=1e-12)
    assert delta.distance == pytest.approx(0.0, abs=1e-12)
    sol.reverse("husky", 0, 0)
    assert sol.drift() < 1e-9


def test_a_subarea_cannot_be_served_twice(tiny) -> None:
    """C1 by construction: the representation refuses, it does not check."""
    sol = Solution(tiny)
    sol.insert("husky", 5)
    with pytest.raises(ValueError, match="already on route"):
        sol.insert("turtlebot", 5)
    with pytest.raises(ValueError, match="not on any route"):
        sol.remove(6)


def test_can_insert_refuses_an_inaccessible_subarea(tiny) -> None:
    blocked = tiny.a.copy()
    blocked[tiny.robot_index("husky"), 2] = False
    sol = Solution(replace(tiny, a=blocked))

    assert not sol.can_insert("husky", 2)
    assert sol.cheapest_insertion("husky", 2) is None
    assert sol.can_insert("turtlebot", 2)


def test_can_insert_refuses_what_the_budget_cannot_pay_for(tiny) -> None:
    """The budget prunes insertion candidates, in constant time."""
    sol = Solution(tiny)
    empty_cost = sol.routes["husky"].energy
    needed = empty_cost + sol.insertion_delta("husky", 8).energy

    generous = Solution(replace(tiny, budget=np.full(tiny.n_robots, needed + 1.0)))
    assert generous.can_insert("husky", 8)

    tight = Solution(replace(tiny, budget=np.full(tiny.n_robots, needed - 1e-3)))
    assert not tight.can_insert("husky", 8)
    assert tight.cheapest_insertion("husky", 8) is None
    assert tight.cheapest_insertion("husky", 8, feasible_only=False) is not None


def test_cheapest_insertion_agrees_with_brute_force(tiny) -> None:
    sol = Solution(tiny)
    for h in (1, 3, 5, 7):
        sol.insert("husky", h)

    best = sol.cheapest_insertion("husky", 2)
    assert best is not None

    costs = []
    for pos in range(len(sol.routes["husky"].stops) + 1):
        trial = sol.copy()
        trial.insert("husky", 2, pos)
        trial.resync()  # brute force: recompute, do not trust the delta
        costs.append((trial.routes["husky"].time, pos))
    assert best[0] == min(costs)[1]


def test_copy_is_independent(tiny) -> None:
    sol = Solution(tiny)
    sol.insert("husky", 1)
    clone = sol.copy()
    clone.insert("husky", 2)

    assert sol.routes["husky"].stops == [1]
    assert clone.routes["husky"].stops == [1, 2]
    assert 2 in sol.postponed and 2 not in clone.postponed


def test_route_ids_survive_a_re_partition(tiny) -> None:
    """Positions index one instance; ids are what cross a process boundary."""
    sol = Solution(tiny, {"husky": [0, 1], "turtlebot": [2]})
    ids = sol.route_ids()
    assert ids["husky"] == [tiny.subareas[0].id, tiny.subareas[1].id]
    assert sol.postponed_ids() == sorted(
        h.id for i, h in enumerate(tiny.subareas) if i not in (0, 1, 2)
    )


def test_drift_catches_a_tampered_cost(tiny) -> None:
    sol = Solution(tiny, {"husky": [0, 1]})
    assert sol.drift() < 1e-9
    sol.routes["husky"].time += 5.0
    assert sol.drift() == pytest.approx(5.0)
    sol.resync()
    assert sol.drift() < 1e-9


def test_from_arcs_rebuilds_the_sequence(tiny) -> None:
    sol = Solution(tiny, {"husky": [0, 4], "turtlebot": [7]})
    arcs = {}
    for rid, route in sol.routes.items():
        nodes = [
            tiny.origin_node[rid],
            *(tiny.node_of_subarea[tiny.subareas[h].id] for h in route.stops),
            tiny.base_node,
        ]
        arcs[rid] = list(zip(nodes, nodes[1:]))

    rebuilt = Solution.from_arcs(tiny, arcs)
    assert rebuilt.route_ids() == sol.route_ids()
    assert rebuilt.makespan == pytest.approx(sol.makespan)


def test_from_arcs_detects_a_subtour(tiny) -> None:
    """C5, where it actually bites: MTZ and the flow model exist to forbid this."""
    n0 = tiny.node_of_subarea[tiny.subareas[0].id]
    n1 = tiny.node_of_subarea[tiny.subareas[1].id]
    n2 = tiny.node_of_subarea[tiny.subareas[2].id]
    arcs = {
        "husky": [
            (tiny.origin_node["husky"], n0),
            (n0, tiny.base_node),
            (n1, n2),  # a disconnected cycle, exactly what a missing C5 allows
            (n2, n1),
        ],
        "turtlebot": [(tiny.origin_node["turtlebot"], tiny.base_node)],
    }
    with pytest.raises(ValueError, match="subtour"):
        Solution.from_arcs(tiny, arcs)


def test_from_arcs_rejects_a_broken_arc_set(tiny) -> None:
    n0 = tiny.node_of_subarea[tiny.subareas[0].id]
    with pytest.raises(ValueError, match="no arc out of"):
        Solution.from_arcs(tiny, {"husky": [(tiny.origin_node["husky"], n0)], "turtlebot": []})
    with pytest.raises(ValueError, match="leaves node"):
        Solution.from_arcs(
            tiny,
            {
                "husky": [
                    (tiny.origin_node["husky"], n0),
                    (tiny.origin_node["husky"], tiny.base_node),
                ]
            },
        )


def test_makespan_is_the_slowest_route(tiny) -> None:
    """An idle robot can be the slowest: its drive home counts."""
    sol = Solution(tiny, {"husky": [0, 1, 2, 3]})
    times = {rid: r.time for rid, r in sol.routes.items()}

    assert sol.makespan == pytest.approx(max(times.values()))
    assert sol.makespan == pytest.approx(times["turtlebot"])
    assert sol.routes["turtlebot"].is_empty
    assert sol.route_energy == pytest.approx(
        sum(r.energy for r in sol.routes.values())
    )
    # The Husky idles from the end of its route until the TurtleBot's.
    assert sol.total_energy == pytest.approx(sol.route_energy + sol.idle_energy)
    assert sol.idle_energy > 0
