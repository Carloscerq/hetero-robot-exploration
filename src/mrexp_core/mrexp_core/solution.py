"""Routes, with O(1) delta evaluation for insertions, removals and 2-opt.

A route is a sequence of subareas, so subtours cannot be represented; the only
place they can appear is :meth:`Solution.from_arcs`. Every route ends at the
base, including an empty one.

Incremental sums drift from a full recompute in the last bits: :meth:`drift`
measures it and :meth:`resync` clears it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from mrexp_core.instance import Instance

__all__ = ["Delta", "Route", "Solution"]


@dataclass(frozen=True)
class Delta:
    """What a move costs a route: all three figures, so no caller re-derives one."""

    time: float = 0.0
    energy: float = 0.0
    distance: float = 0.0

    def __add__(self, other: "Delta") -> "Delta":
        return Delta(
            self.time + other.time,
            self.energy + other.energy,
            self.distance + other.distance,
        )

    def __neg__(self) -> "Delta":
        return Delta(-self.time, -self.energy, -self.distance)

    @property
    def is_finite(self) -> bool:
        return all(
            v == v and abs(v) != float("inf")
            for v in (self.time, self.energy, self.distance)
        )


@dataclass
class Route:
    """One robot's ordered subareas, with its cached ``c_r`` and ``g_r``."""

    robot: str
    index: int
    """The robot's row in the instance arrays."""

    stops: list[int] = field(default_factory=list)
    """Subarea **positions** (columns of ``instance.a``), in visit order."""

    time: float = 0.0
    """``c_r``: travel + sweep time, origin to base."""

    energy: float = 0.0
    """``g_r``: ``Σ e_r d_ij`` + ``Σ ε_rh``."""

    distance: float = 0.0

    def __len__(self) -> int:
        return len(self.stops)

    @property
    def is_empty(self) -> bool:
        return not self.stops

    def copy(self) -> "Route":
        return Route(
            self.robot, self.index, list(self.stops), self.time, self.energy, self.distance
        )


class Solution:
    """An assignment of subareas to routes, plus whatever is postponed.

    Mutated in place via the delta methods; :meth:`copy` keeps an incumbent.
    """

    def __init__(
        self,
        instance: Instance,
        routes: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        self.instance = instance
        self._node = [instance.node_of_subarea[h.id] for h in instance.subareas]
        self.routes: dict[str, Route] = {
            rid: Route(rid, r) for r, rid in enumerate(instance.robots)
        }
        self.reported_makespan: float | None = None
        """``T`` as a solver reported it, checked against the routes by
        ``validate.makespan``. ``None`` when nothing was claimed.
        """
        self._owner: dict[int, str] = {}
        for rid, route in self.routes.items():
            self._set_costs(route)
        if routes:
            for rid, stops in routes.items():
                for h in stops:
                    self.insert(rid, h)

    @property
    def postponed(self) -> set[int]:
        """``z_h = 1``: every subarea no route holds. Derived, never stored."""
        return set(range(self.instance.n_subareas)) - set(self._owner)

    @property
    def assignment(self) -> dict[int, str]:
        """Subarea position -> robot id, for the ``y_rh`` the model talks about."""
        return dict(self._owner)

    def owner(self, h: int) -> str | None:
        return self._owner.get(h)

    def node_of(self, h: int) -> int:
        """Node index of a subarea position: the row/column into ``instance.d``."""
        return self._node[h]

    @property
    def makespan(self) -> float:
        """``T``: the slowest route."""
        return max((r.time for r in self.routes.values()), default=0.0)

    @property
    def total_energy(self) -> float:
        """``E_total``: :attr:`route_energy` plus :attr:`idle_energy`."""
        return self.route_energy + self.idle_energy

    @property
    def route_energy(self) -> float:
        """``Σ_r g_r``: what the routes themselves cost."""
        return sum(r.energy for r in self.routes.values())

    @property
    def idle_energy(self) -> float:
        """``Σ_r p_idle,r · (T − c_r) / 3600`` Wh: idling from route end to makespan.
        Zero when ``idle_to_makespan`` is off.
        """
        if not getattr(self.instance, "idle_to_makespan", True):
            return 0.0
        t = self.makespan
        return sum(
            self.instance.spec(rid).idle_power * (t - r.time) / 3600.0
            for rid, r in self.routes.items()
        )

    @property
    def total_distance(self) -> float:
        return sum(r.distance for r in self.routes.values())

    def route_ids(self) -> dict[str, list[int]]:
        """Routes as subarea ids, which survive a re-partition."""
        return {
            rid: [self.instance.subareas[h].id for h in route.stops]
            for rid, route in self.routes.items()
        }

    def postponed_ids(self) -> list[int]:
        return sorted(self.instance.subareas[h].id for h in self.postponed)

    def insertion_delta(self, robot: str, h: int, pos: int | None = None) -> Delta:
        """Cost of putting ``h`` at ``pos`` in ``robot``'s route. O(1).
        ``inf`` when an arc is not in ``A_r``.
        """
        route = self.routes[robot]
        pos = len(route.stops) if pos is None else pos
        prev_node, next_node = self._neighbours(route, pos)
        node = self._node[h]
        r = route.index
        d = self.instance.d

        delta_d = d[r, prev_node, node] + d[r, node, next_node] - d[r, prev_node, next_node]
        return self._delta(r, delta_d, h, +1)

    def removal_delta(self, robot: str, pos: int) -> Delta:
        """Cost of taking the subarea at ``pos`` out. O(1), and negative."""
        route = self.routes[robot]
        h = route.stops[pos]
        prev_node, next_node = self._neighbours(route, pos, skip=True)
        node = self._node[h]
        r = route.index
        d = self.instance.d

        delta_d = d[r, prev_node, next_node] - d[r, prev_node, node] - d[r, node, next_node]
        return self._delta(r, delta_d, h, -1)

    def reversal_delta(self, robot: str, i: int, j: int) -> Delta:
        """Cost of reversing ``stops[i:j+1]`` (2-opt) in O(1). Needs symmetric distances."""
        route = self.routes[robot]
        if not 0 <= i <= j < len(route.stops):
            raise IndexError(f"segment [{i}, {j}] outside a route of {len(route.stops)}")
        r = route.index
        d = self.instance.d
        prev_node, _ = self._neighbours(route, i)
        # `skip` makes this the node after the segment, not its last stop.
        _, next_node = self._neighbours(route, j, skip=True)
        first, last = self._node[route.stops[i]], self._node[route.stops[j]]

        delta_d = (
            d[r, prev_node, last]
            + d[r, first, next_node]
            - d[r, prev_node, first]
            - d[r, last, next_node]
        )
        return self._delta(r, delta_d, None, 0)

    def can_insert(self, robot: str, h: int, pos: int | None = None) -> bool:
        """``a_rh``, the arcs exist and the energy budget still holds afterwards."""
        r = self.routes[robot].index
        if not self.instance.a[r, h] or h in self._owner:
            return False
        delta = self.insertion_delta(robot, h, pos)
        if not delta.is_finite:
            return False
        return self.routes[robot].energy + delta.energy <= self.instance.budget[r] + 1e-9

    def insert(self, robot: str, h: int, pos: int | None = None) -> Delta:
        """Insert and apply the delta. Raises on a double assignment."""
        if h in self._owner:
            raise ValueError(f"subarea position {h} is already on route {self._owner[h]!r}")
        route = self.routes[robot]
        pos = len(route.stops) if pos is None else pos
        delta = self.insertion_delta(robot, h, pos)
        route.stops.insert(pos, h)
        self._owner[h] = robot
        self._apply(route, delta)
        return delta

    def remove(self, h: int) -> Delta:
        """Remove by subarea position, wherever it is. It becomes ``z_h = 1``."""
        robot = self._owner.get(h)
        if robot is None:
            raise ValueError(f"subarea position {h} is not on any route")
        return self.remove_at(robot, self.routes[robot].stops.index(h))

    def remove_at(self, robot: str, pos: int) -> Delta:
        route = self.routes[robot]
        delta = self.removal_delta(robot, pos)
        h = route.stops.pop(pos)
        del self._owner[h]
        self._apply(route, delta)
        return delta

    def reverse(self, robot: str, i: int, j: int) -> Delta:
        delta = self.reversal_delta(robot, i, j)
        route = self.routes[robot]
        route.stops[i : j + 1] = reversed(route.stops[i : j + 1])
        self._apply(route, delta)
        return delta

    def cheapest_insertion(
        self, robot: str, h: int, *, feasible_only: bool = True
    ) -> tuple[int, Delta] | None:
        """Best position for ``h`` on this route, by time. O(route length)."""
        route = self.routes[robot]
        if h in self._owner or not self.instance.a[route.index, h]:
            return None
        best: tuple[int, Delta] | None = None
        for pos in range(len(route.stops) + 1):
            delta = self.insertion_delta(robot, h, pos)
            if not delta.is_finite:
                continue
            if feasible_only and (
                route.energy + delta.energy > self.instance.budget[route.index] + 1e-9
            ):
                continue
            if best is None or delta.time < best[1].time:
                best = (pos, delta)
        return best

    def copy(self) -> "Solution":
        clone = Solution.__new__(Solution)
        clone.instance = self.instance
        clone._node = self._node
        clone.routes = {rid: route.copy() for rid, route in self.routes.items()}
        clone._owner = dict(self._owner)
        clone.reported_makespan = self.reported_makespan
        return clone

    def route_cost(self, robot: str) -> Delta:
        """Full recompute of one route; reference for the delta algebra."""
        route = self.routes[robot]
        r = route.index
        inst = self.instance
        spec = inst.spec(robot)
        nodes = [inst.origin_node[robot], *(self._node[h] for h in route.stops), inst.base_node]

        distance = sum(float(inst.d[r, i, j]) for i, j in zip(nodes, nodes[1:]))
        serve_time = sum(float(inst.tau[r, h]) for h in route.stops)
        serve_energy = sum(float(inst.eps[r, h]) for h in route.stops)
        return Delta(
            time=distance / spec.model_speed + serve_time,
            energy=spec.travel_energy_per_m * distance + serve_energy,
            distance=distance,
        )

    def drift(self) -> float:
        """Largest gap between a cached cost and a from-scratch recompute.
        A value that is not tiny means a delta is wrong, not imprecise.
        """
        worst = 0.0
        for rid, route in self.routes.items():
            exact = self.route_cost(rid)
            worst = max(
                worst,
                abs(exact.time - route.time),
                abs(exact.energy - route.energy),
                abs(exact.distance - route.distance),
            )
        return worst

    def resync(self) -> None:
        """Replace cached costs with recomputed ones. O(total route length)."""
        for rid, route in self.routes.items():
            self._set_costs(route)

    @classmethod
    def from_arcs(
        cls, instance: Instance, arcs: Mapping[str, Iterable[tuple[int, int]]]
    ) -> "Solution":
        """Rebuild sequences from a MILP's ``x_rij``.

        Raises if arcs are left over after walking each robot to the base (a subtour).
        """
        solution = cls(instance)
        node_to_h = {node: h for h, node in enumerate(solution._node)}
        for rid, arc_list in arcs.items():
            successor: dict[int, int] = {}
            for i, j in arc_list:
                if i in successor:
                    raise ValueError(f"robot {rid!r} leaves node {i} twice")
                successor[i] = j
            node = instance.origin_node[rid]
            seen = {node}
            while node != instance.base_node:
                if node not in successor:
                    raise ValueError(f"robot {rid!r} has no arc out of node {node}")
                node = successor.pop(node)
                if node in seen:
                    raise ValueError(f"robot {rid!r} revisits node {node}")
                seen.add(node)
                if node != instance.base_node:
                    solution.insert(rid, node_to_h[node])
            if successor:
                raise ValueError(
                    f"robot {rid!r} has a subtour: {len(successor)} arc(s) "
                    "unreachable from its origin (C5)"
                )
        return solution

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Solution(T={self.makespan:.1f}s, E={self.total_energy:.1f}Wh, "
            f"routes={self.route_ids()}, postponed={self.postponed_ids()})"
        )

    def _neighbours(self, route: Route, pos: int, *, skip: bool = False) -> tuple[int, int]:
        """Node indices bracketing ``pos``; ``skip`` excludes the stop there."""
        inst = self.instance
        before = (
            inst.origin_node[route.robot] if pos == 0 else self._node[route.stops[pos - 1]]
        )
        after_pos = pos + 1 if skip else pos
        after = (
            inst.base_node
            if after_pos >= len(route.stops)
            else self._node[route.stops[after_pos]]
        )
        return before, after

    def _delta(self, r: int, delta_d: float, h: int | None, sign: int) -> Delta:
        spec = self.instance.spec(self.instance.robots[r])
        serve_t = sign * float(self.instance.tau[r, h]) if h is not None else 0.0
        serve_e = sign * float(self.instance.eps[r, h]) if h is not None else 0.0
        return Delta(
            time=float(delta_d) / spec.model_speed + serve_t,
            energy=spec.travel_energy_per_m * float(delta_d) + serve_e,
            distance=float(delta_d),
        )

    def _apply(self, route: Route, delta: Delta) -> None:
        route.time += delta.time
        route.energy += delta.energy
        route.distance += delta.distance

    def _set_costs(self, route: Route) -> None:
        exact = self.route_cost(route.robot)
        route.time, route.energy, route.distance = exact.time, exact.energy, exact.distance
