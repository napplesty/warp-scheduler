"""MILP solver for warp-specialized pipeline scheduling (Big-M method).

Variables
    z[i,c] or z[k,i,c]  warp-count selection (per-stage or per-tile)
    d[i] or d[k,i]       effective duration
    x[k,i,j]             warp j participates in tile k's stage i
    s[k,i] / e[k,i]      start / end time
    o[k,i,k',i']         disjunctive ordering
    C_max                makespan (objective)

Constraints
    C1 z-selection  C2 duration  C3 end=start+d  C4 makespan
    C5 precedence (DAG edges + edge latency)
    C6 buffer       C7 warp-count  C8 disjunctive  C10 auto tile-order
"""

import pulp
from collections import deque
from .model import (
    WarpProblem, Schedule, Assignment, ScheduledOp, StageConfig,
)


class WarpSchedulerMILP:

    def __init__(self, problem: WarpProblem, big_m: float | None = None):
        self.problem = problem
        if big_m is None:
            total = sum(s.duration for s in problem.stages)
            self.big_m = problem.num_tiles * total * 2 + 1.0
        else:
            self.big_m = big_m
        self._model: pulp.LpProblem | None = None
        self._vars: dict | None = None

    def build(self) -> None:
        p = self.problem
        K, N, M = p.num_tiles, p.num_stages, p.num_warps
        B, BIG = p.num_buffers, self.big_m
        eligible = self._compute_eligibility()
        edges = p.resolved_deps
        self._validate_dag(N, edges)
        ptw = p.per_tile_warp_count

        model = pulp.LpProblem("WarpScheduler", pulp.LpMinimize)

        max_c: dict[int, int] = {}
        for i in range(N):
            mc = min(p.stages[i].max_warps, len(eligible[i]))
            max_c[i] = max(mc, 1)

        # z / d variables
        if ptw:
            z = {(k, i, c): pulp.LpVariable(f"z_{k}_{i}_{c}", cat="Binary")
                 for k in range(K) for i in range(N) for c in range(1, max_c[i] + 1)}
            d = {(k, i): pulp.LpVariable(f"d_{k}_{i}", lowBound=0)
                 for k in range(K) for i in range(N)}
        else:
            z = {(i, c): pulp.LpVariable(f"z_{i}_{c}", cat="Binary")
                 for i in range(N) for c in range(1, max_c[i] + 1)}
            d = {i: pulp.LpVariable(f"d_{i}", lowBound=0) for i in range(N)}

        x: dict[tuple, pulp.LpVariable] = {}
        for k in range(K):
            for i in range(N):
                for j in eligible[i]:
                    x[k, i, j] = pulp.LpVariable(f"x_{k}_{i}_{j}", cat="Binary")

        s, e = self._time_vars(K, N)
        c_max = pulp.LpVariable("Cmax", lowBound=0)
        o = self._order_vars(K, N)

        model += c_max, "obj"

        # C1: exactly one warp count
        if ptw:
            for k in range(K):
                for i in range(N):
                    model += (pulp.lpSum(z[k, i, c] for c in range(1, max_c[i] + 1)) == 1, f"c1_{k}_{i}")
        else:
            for i in range(N):
                model += (pulp.lpSum(z[i, c] for c in range(1, max_c[i] + 1)) == 1, f"c1_{i}")

        # C2: effective duration
        if ptw:
            for k in range(K):
                for i in range(N):
                    model += (d[k, i] == pulp.lpSum(
                        (p.stages[i].duration / c) * z[k, i, c]
                        for c in range(1, max_c[i] + 1)), f"c2_{k}_{i}")
        else:
            for i in range(N):
                model += (d[i] == pulp.lpSum(
                    (p.stages[i].duration / c) * z[i, c]
                    for c in range(1, max_c[i] + 1)), f"c2_{i}")

        # C3: end = start + d
        for k in range(K):
            for i in range(N):
                dv = d[k, i] if ptw else d[i]
                model += (e[k, i] == s[k, i] + dv, f"c3_{k}_{i}")

        # C4: makespan
        # Use last stage in topological order; for linear chain that's N-1
        last_stages = self._sink_stages(N, edges)
        for k in range(K):
            for i in last_stages:
                model += (c_max >= e[k, i], f"c4_{k}_{i}")

        # C5: precedence (DAG edges + edge latency)
        for pred, succ in edges:
            lat = p.edge_latency.get((pred, succ), 0.0)
            for k in range(K):
                model += (s[k, succ] >= e[k, pred] + lat, f"c5_{k}_{pred}_{succ}")

        # C6: buffer reuse on DAG edges
        if B > 0:
            for pred, succ in edges:
                for k in range(K - B):
                    model += (s[k + B, succ] >= e[k, pred], f"c6_{k}_{pred}_{succ}")

        # C7: warp-count consistency
        for k in range(K):
            for i in range(N):
                if ptw:
                    nvar = pulp.lpSum(c * z[k, i, c] for c in range(1, max_c[i] + 1))
                else:
                    nvar = pulp.lpSum(c * z[i, c] for c in range(1, max_c[i] + 1))
                model += (
                    pulp.lpSum(x[k, i, j] for j in eligible[i]) == nvar, f"c7_{k}_{i}")

        # C8: disjunctive (Big-M)
        for j in range(M):
            for (k, i, k2, i2), ov in o.items():
                if (k, i, j) not in x or (k2, i2, j) not in x:
                    continue
                model += (
                    s[k2, i2] >= e[k, i]
                    - BIG * (1 - ov) - BIG * (2 - x[k, i, j] - x[k2, i2, j]),
                    f"c8a_{j}_{k}_{i}_{k2}_{i2}")
                model += (
                    s[k, i] >= e[k2, i2]
                    - BIG * ov - BIG * (2 - x[k, i, j] - x[k2, i2, j]),
                    f"c8b_{j}_{k}_{i}_{k2}_{i2}")

        # C10: auto tile-ordering for single-eligible-warp stages with max_warps=1
        for i in range(N):
            if len(eligible[i]) == 1 and max_c[i] <= 1:
                for k in range(K - 1):
                    model += (s[k + 1, i] >= e[k, i], f"c10_{k}_{i}")

        self._model = model
        self._vars = {
            "z": z, "d": d, "x": x, "s": s, "e": e,
            "c_max": c_max, "o": o, "eligible": eligible, "max_c": max_c,
        }

    def solve(
        self,
        solver: pulp.LpSolver | None = None,
        time_limit: float | None = None,
    ) -> Schedule:
        if self._model is None:
            self.build()
        if solver is None:
            kw: dict = {"msg": 1, "threads": 4}
            if time_limit is not None:
                kw["timeLimit"] = time_limit
            solver = pulp.HiGHS(**kw)
        status = self._model.solve(solver)
        label = pulp.LpStatus[status]
        if label == "Infeasible":
            raise RuntimeError("Problem is infeasible.")
        if label not in ("Optimal", "Not Solved"):
            raise RuntimeError(f"Solver failed (status={label}).")
        return self._extract()

    def _compute_eligibility(self) -> dict[int, list[int]]:
        p = self.problem
        return {i: list(p.stage_eligibility.get(i, range(p.num_warps)))
                for i in range(p.num_stages)}

    def _time_vars(self, K, N):
        s = {(k, i): pulp.LpVariable(f"s_{k}_{i}", lowBound=0)
             for k in range(K) for i in range(N)}
        e = {(k, i): pulp.LpVariable(f"e_{k}_{i}", lowBound=0)
             for k in range(K) for i in range(N)}
        return s, e

    def _order_vars(self, K, N):
        o: dict[tuple, pulp.LpVariable] = {}
        for k in range(K):
            for k2 in range(k + 1, K):
                for i in range(N):
                    for i2 in range(N):
                        o[k, i, k2, i2] = pulp.LpVariable(
                            f"o_{k}_{i}_{k2}_{i2}", cat="Binary")
        return o

    def _val(self, v) -> float:
        return pulp.value(v)

    @staticmethod
    def _sink_stages(N: int, edges: list[tuple[int, int]]) -> list[int]:
        preds = {pred for pred, _ in edges}
        return [i for i in range(N) if i not in preds] or [N - 1]

    @staticmethod
    def _validate_dag(N: int, edges: list[tuple[int, int]]):
        adj: dict[int, list[int]] = {i: [] for i in range(N)}
        indeg = [0] * N
        for pred, succ in edges:
            if pred < 0 or pred >= N or succ < 0 or succ >= N:
                raise ValueError(f"Invalid edge ({pred}, {succ}) for {N} stages")
            adj[pred].append(succ)
            indeg[succ] += 1
        q = deque(i for i in range(N) if indeg[i] == 0)
        visited = 0
        while q:
            node = q.popleft()
            visited += 1
            for nb in adj[node]:
                indeg[nb] -= 1
                if indeg[nb] == 0:
                    q.append(nb)
        if visited != N:
            raise ValueError("Dependency graph contains a cycle")

    def _extract(self) -> Schedule:
        p = self.problem
        K, N = p.num_tiles, p.num_stages
        v = self._vars
        eligible, max_c = v["eligible"], v["max_c"]
        ptw = p.per_tile_warp_count

        stage_configs: list[StageConfig] = []
        warp_of_tile: dict[tuple[int, int], list[int]] = {}

        for i in range(N):
            # extract representative warp count (first tile's choice)
            chosen_c = 1
            if ptw:
                for c in range(1, max_c[i] + 1):
                    if self._val(v["z"][0, i, c]) > 0.5:
                        chosen_c = c
                        break
                eff_dur = self._val(v["d"][0, i])
            else:
                for c in range(1, max_c[i] + 1):
                    if self._val(v["z"][i, c]) > 0.5:
                        chosen_c = c
                        break
                eff_dur = self._val(v["d"][i])

            stage_configs.append(StageConfig(
                stage_idx=i, stage_name=p.stages[i].name,
                warps_per_tile=chosen_c, base_duration=p.stages[i].duration,
                effective_duration=eff_dur))

            for k in range(K):
                warp_of_tile[(k, i)] = [
                    j for j in eligible[i]
                    if (k, i, j) in v["x"] and self._val(v["x"][k, i, j]) > 0.5
                ]

        stage_warp_set: dict[int, set[int]] = {}
        for k in range(K):
            for i in range(N):
                for j in warp_of_tile[(k, i)]:
                    stage_warp_set.setdefault(i, set()).add(j)

        assignments = [Assignment(i, p.stages[i].name, j)
                       for i in sorted(stage_warp_set)
                       for j in sorted(stage_warp_set[i])]

        operations = [ScheduledOp(k, i, p.stages[i].name, j,
                                  self._val(v["s"][k, i]), self._val(v["e"][k, i]))
                      for k in range(K) for i in range(N)
                      for j in warp_of_tile[(k, i)]]

        makespan = self._val(v["c_max"])
        throughput = K / makespan if makespan > 0 else float("inf")
        return Schedule(stage_configs, assignments, operations, makespan, throughput)
