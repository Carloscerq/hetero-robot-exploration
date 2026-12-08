from __future__ import annotations

import time
import numpy as np

from mrexp_core.instance import Instance
from mrexp_core.metrics import DEFAULT_ALPHA, DEFAULT_BIG_M, References
from mrexp_core.solution import Solution
from mrexp_core.solvers import greedy
from mrexp_core.solvers import Result, SolveStats

__all__ = ["solve", "lp_bound", "MILPUnavailable"]


class MILPUnavailable(RuntimeError):
    """PuLP or HiGHS is missing -- an offline extra, never a runtime dependency."""


def _pulp():
    try:
        import pulp
    except ImportError as exc:
        raise MILPUnavailable(
            "the MILP reference needs pulp + highspy: "
            "pip install -r requirements/mrexp.txt"
        ) from exc
    return pulp


def _arcs(instance: Instance, r: int, robot: str) -> list[tuple[int, int]]:
    """``A_r``: what robot ``r`` may actually traverse."""
    origin = instance.origin_node[robot]
    base = instance.base_node
    served = [
        instance.node_of_subarea[h.id]
        for i, h in enumerate(instance.subareas)
        if instance.a[r, i]
    ]
    out: list[tuple[int, int]] = [(origin, base)]
    out += [(origin, n) for n in served]
    out += [(n, base) for n in served]
    out += [(i, j) for i in served for j in served if i != j]
    return [(i, j) for i, j in out if np.isfinite(instance.d[r, i, j])]


def _build(
    instance: Instance,
    *,
    refs: References | None,
    alpha: float,
    big_m: float,
    formulation: str,
    t_max: float | None,
    relax: bool,
):
    """Assemble the model. Shared by :func:`solve` and :func:`lp_bound`."""
    pulp = _pulp()
    if formulation not in ("mtz", "scf"):
        raise ValueError(f"formulation must be 'mtz' or 'scf', got {formulation!r}")

    n_h = instance.n_subareas
    kind = "Continuous" if relax else "Binary"
    model = pulp.LpProblem("mrexp_step", pulp.LpMinimize)

    def binary(name: str):
        """``relax=True`` turns every binary into its own LP relaxation."""
        return model.add_variable(name, 0, 1, kind)

    arcs = {rid: _arcs(instance, r, rid) for r, rid in enumerate(instance.robots)}
    x = {
        (rid, i, j): binary(f"x_{rid}_{i}_{j}")
        for rid in instance.robots
        for i, j in arcs[rid]
    }
    y = {
        (rid, h): binary(f"y_{rid}_{h}")
        for r, rid in enumerate(instance.robots)
        for h in range(n_h)
        if instance.a[r, h]
    }
    z = {h: binary(f"z_{h}") for h in range(n_h)}
    makespan = model.add_variable("T", 0, None, "Continuous")

    for h in range(n_h):
        model.addConstraint(
            pulp.lpSum(y[rid, h] for rid in instance.robots if (rid, h) in y) + z[h] == 1,
            f"c1_assign_{h}",
        )

    node_of = {h: instance.node_of_subarea[instance.subareas[h].id] for h in range(n_h)}
    energy_terms = []
    idle_terms = []
    for r, rid in enumerate(instance.robots):
        spec = instance.spec(rid)
        origin, base = instance.origin_node[rid], instance.base_node
        out_of = {}
        into = {}
        for i, j in arcs[rid]:
            out_of.setdefault(i, []).append((i, j))
            into.setdefault(j, []).append((i, j))

        for h in range(n_h):
            if (rid, h) not in y:
                continue
            node = node_of[h]
            model.addConstraint(
                pulp.lpSum(x[rid, i, j] for i, j in into.get(node, [])) == y[rid, h],
                f"c3_in_{rid}_{h}",
            )
            model.addConstraint(
                pulp.lpSum(x[rid, i, j] for i, j in out_of.get(node, [])) == y[rid, h],
                f"c3_out_{rid}_{h}",
            )

        model.addConstraint(
            pulp.lpSum(x[rid, i, j] for i, j in out_of.get(origin, [])) == 1,
            f"c4_start_{rid}",
        )
        model.addConstraint(
            pulp.lpSum(x[rid, i, j] for i, j in into.get(base, [])) == 1,
            f"c4_end_{rid}",
        )

        # makespan
        route_time = pulp.lpSum(
            float(instance.d[r, i, j]) / spec.model_speed * x[rid, i, j] for i, j in arcs[rid]
        ) + pulp.lpSum(
            float(instance.tau[r, h]) * y[rid, h] for h in range(n_h) if (rid, h) in y
        )
        model.addConstraint(makespan >= route_time, f"c6_makespan_{rid}")

        if getattr(instance, "idle_to_makespan", True):
            idle_terms.append(spec.idle_power / 3600.0 * (makespan - route_time))

        # energy, with the reserve already inside the budget
        route_energy = pulp.lpSum(
            spec.travel_energy_per_m * float(instance.d[r, i, j]) * x[rid, i, j]
            for i, j in arcs[rid]
        ) + pulp.lpSum(
            float(instance.eps[r, h]) * y[rid, h] for h in range(n_h) if (rid, h) in y
        )
        model.addConstraint(
            route_energy <= float(instance.budget[r]), f"c7_energy_{rid}"
        )
        energy_terms.append(route_energy)

        served_nodes = [node_of[h] for h in range(n_h) if (rid, h) in y]
        if formulation == "mtz":
            order = {
                node: model.add_variable(
                    f"p_{rid}_{node}", 1, max(1, len(served_nodes)), "Continuous"
                )
                for node in served_nodes
            }
            for i, j in arcs[rid]:
                if i in order and j in order:
                    model.addConstraint(
                        order[i] - order[j] + len(served_nodes) * x[rid, i, j]
                        <= len(served_nodes) - 1,
                        f"c5_mtz_{rid}_{i}_{j}",
                    )
        else:
            flow = {
                (i, j): model.add_variable(
                    f"f_{rid}_{i}_{j}", 0, max(1, len(served_nodes)), "Continuous"
                )
                for i, j in arcs[rid]
            }
            for i, j in arcs[rid]:
                model.addConstraint(
                    flow[i, j] <= len(served_nodes) * x[rid, i, j],
                    f"c5_cap_{rid}_{i}_{j}",
                )
            model.addConstraint(
                pulp.lpSum(flow[i, j] for i, j in out_of.get(origin, []))
                == pulp.lpSum(y[rid, h] for h in range(n_h) if (rid, h) in y),
                f"c5_source_{rid}",
            )
            for h in range(n_h):
                if (rid, h) not in y:
                    continue
                node = node_of[h]
                model.addConstraint(
                    pulp.lpSum(flow[i, j] for i, j in into.get(node, []))
                    - pulp.lpSum(flow[i, j] for i, j in out_of.get(node, []))
                    == y[rid, h],
                    f"c5_flow_{rid}_{h}",
                )

    total_energy = pulp.lpSum(energy_terms) + pulp.lpSum(idle_terms)
    total_unknown = sum(h.unknown_area for h in instance.subareas)
    postponement = (
        pulp.lpSum(
            instance.subareas[h].unknown_area / total_unknown * z[h] for h in range(n_h)
        )
        if total_unknown > 0
        else 0
    )

    reference = refs or References(time=1.0, energy=1.0, source="unnormalized")
    if t_max is None:
        model.setObjective(
            alpha * makespan / reference.safe_time
            + (1.0 - alpha) * total_energy / reference.safe_energy
            + big_m * postponement
        )
    else:
        model.setObjective(total_energy / reference.safe_energy + big_m * postponement)
        model.addConstraint(makespan <= t_max, "epsilon_makespan")

    return model, x, y, z, makespan, arcs


def solve(
    instance: Instance,
    *,
    refs: References | None = None,
    alpha: float = DEFAULT_ALPHA,
    big_m: float = DEFAULT_BIG_M,
    formulation: str = "scf",
    t_max: float | None = None,
    time_limit: float | None = 60.0,
    msg: bool = False,
    warm_start: Solution | None = None,
    floor: bool = True,
) -> Result:
    """Solve to proven optimality, or report that the time limit bit first.
    """
    pulp = _pulp()
    started = time.perf_counter()
    model, x, y, z, makespan, arcs = _build(
        instance,
        refs=refs,
        alpha=alpha,
        big_m=big_m,
        formulation=formulation,
        t_max=t_max,
        relax=False,
    )
    fallback: Result | None = None
    if warm_start is None and (floor or True):
        fallback = greedy.solve(instance, refs=refs)
        warm_start = fallback.solution
    seeded = _seed(warm_start, instance, x, y, z, makespan, arcs)

    solved = model.solve(pulp.HiGHS(msg=msg, timeLimit=time_limit, warmStart=seeded))
    wall = time.perf_counter() - started
    name = f"milp[{formulation}]"
    status = {"Optimal": "optimal", "TimeLimit": "time_limit", "Infeasible": "infeasible"}.get(
        solved.status.name, solved.status.name.lower()
    )

    if not solved.has_solution:
        # No plan at all. With z_h in the model this should be unreachable
        # TODO: Validate better this
        return Result(
            Solution(instance),
            SolveStats(
                solver=name,
                wall_s=wall,
                status=status,
                extra={"solver_status": solved.status.name},
            ),
        )

    chosen = {
        rid: [(i, j) for i, j in arcs[rid] if _is_set(x[rid, i, j])]
        for rid in instance.robots
    }
    solution = Solution.from_arcs(instance, chosen)
    t_value = float(makespan.value() or 0.0)
    if alpha > 0 and t_max is None:
        solution.reported_makespan = t_value

    reported = float(solved.objective)
    returned = "milp"
    if (
        floor
        and status != "optimal"
        # Weighted form only: under the ε form the greedy plan may break the
        # T <= t_max cap, and its objective is a different function.
        and t_max is None
        and refs is not None
        and fallback is not None
        and fallback.stats.objective is not None
        and fallback.stats.objective < reported - 1e-9
    ):
        solution = fallback.solution
        returned = "greedy"

    bound = solved.best_bound
    gap = None
    if bound is not None and solved.objective not in (None, 0.0):
        gap = abs(solved.objective - bound) / max(abs(solved.objective), 1e-12)

    return Result(
        solution,
        SolveStats(
            solver=name,
            wall_s=wall,
            status=status,
            objective=reported if returned == "milp" else fallback.stats.objective,
            extra={
                "solver_status": solved.status.name,
                "returned": returned,
                "warm_started": seeded,
                "milp_objective": reported,
                "best_bound": bound,
                "mip_gap": gap,
                "t_var_s": t_value,
                "postponed": len(solution.postponed),
                "variables": solved.num_variables,
                "constraints": solved.num_constraints,
                "formulation": formulation,
                "alpha": alpha,
                "t_max": t_max,
            },
        ),
    )


def _seed(
    plan: Solution | None,
    instance: Instance,
    x,
    y,
    z,
    makespan,
    arcs,
) -> bool:
    """Hand a plan to HiGHS as a MIP start. Returns whether anything was set."""
    if plan is None:
        return False
    assignment = plan.assignment
    for rid, route in plan.routes.items():
        nodes = [
            instance.origin_node[rid],
            *(plan.node_of(h) for h in route.stops),
            instance.base_node,
        ]
        used = set(zip(nodes, nodes[1:]))
        for (owner, i, j), var in x.items():
            if owner == rid:
                var.setInitialValue(1 if (i, j) in used else 0)
    for (rid, h), var in y.items():
        var.setInitialValue(1 if assignment.get(h) == rid else 0)
    for h, var in z.items():
        var.setInitialValue(1 if h in plan.postponed else 0)
    makespan.setInitialValue(plan.makespan)
    return True


def lp_bound(
    instance: Instance,
    *,
    refs: References | None = None,
    alpha: float = DEFAULT_ALPHA,
    big_m: float = DEFAULT_BIG_M,
    formulation: str = "scf",
    t_max: float | None = None,
) -> float:
    pulp = _pulp()
    model, *_ = _build(
        instance,
        refs=refs,
        alpha=alpha,
        big_m=big_m,
        formulation=formulation,
        t_max=t_max,
        relax=True,
    )
    solved = model.solve(pulp.HiGHS(mip=False, msg=False))
    if not solved.has_solution:
        raise RuntimeError(f"the LP relaxation did not solve: {solved.status.name}")
    return float(solved.objective)


def _is_set(variable) -> bool:
    value = variable.value()
    return value is not None and value > 0.5
