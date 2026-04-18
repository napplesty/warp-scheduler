"""Fluent builder for warp-specialized pipeline scheduling.

>>> schedule = (
...     Pipeline("my_kernel")
...     .add_stage("Load",    duration=2.0)
...     .add_stage("Compute", duration=5.0, max_warps=2)
...     .add_stage("Store",   duration=1.0)
...     .set_warps(4).set_tiles(8).set_buffers(3)
...     .add_dep("Load", "Compute", latency=0.1)
...     .add_dep("Compute", "Store", latency=0.1)
...     .set_eligibility(Load=[0,1], Compute=[1,2], Store=[2,3])
...     .solve()
... )
"""

from __future__ import annotations
from .model import Stage, WarpProblem, Schedule
from .solver import WarpSchedulerMILP


class Pipeline:

    def __init__(self, name: str = "pipeline"):
        self._name = name
        self._stages: list[Stage] = []
        self._stage_names: dict[str, int] = {}
        self._num_warps: int = 0
        self._num_tiles: int = 0
        self._num_buffers: int = 2
        self._deps: list[tuple[int, int]] = []
        self._edge_latency: dict[tuple[int, int], float] = {}
        self._eligibility: dict[int, list[int]] = {}
        self._big_m: float | None = None
        self._per_tile_warp_count: bool = False

    def add_stage(self, name: str, duration: float, max_warps: int = 1) -> Pipeline:
        if name in self._stage_names:
            raise ValueError(f"Duplicate stage name: {name!r}")
        self._stage_names[name] = len(self._stages)
        self._stages.append(Stage(name=name, duration=duration, max_warps=max_warps))
        return self

    def add_stages(self, *specs: tuple | dict) -> Pipeline:
        for spec in specs:
            if isinstance(spec, dict):
                self.add_stage(**spec)
            elif len(spec) == 2:
                self.add_stage(spec[0], spec[1])
            elif len(spec) == 3:
                self.add_stage(spec[0], spec[1], spec[2])
            else:
                raise ValueError(f"Invalid stage spec: {spec}")
        return self

    def set_warps(self, n: int) -> Pipeline:
        self._num_warps = n
        return self

    def set_tiles(self, n: int) -> Pipeline:
        self._num_tiles = n
        return self

    def set_buffers(self, n: int) -> Pipeline:
        self._num_buffers = n
        return self

    def set_big_m(self, m: float) -> Pipeline:
        self._big_m = m
        return self

    def add_dep(self, pred: str, succ: str, latency: float = 0.0) -> Pipeline:
        pi, si = self._resolve_stage(pred), self._resolve_stage(succ)
        self._deps.append((pi, si))
        if latency != 0.0:
            self._edge_latency[(pi, si)] = latency
        return self

    def add_chain(self, *names: str, latency: float = 0.0) -> Pipeline:
        for a, b in zip(names, names[1:]):
            self.add_dep(a, b, latency=latency)
        return self

    def set_eligibility(self, **mapping: list[int]) -> Pipeline:
        for name, warps in mapping.items():
            self._eligibility[self._resolve_stage(name)] = list(warps)
        return self

    def set_per_tile_warp_count(self, enabled: bool = True) -> Pipeline:
        self._per_tile_warp_count = enabled
        return self

    def build(self) -> WarpSchedulerMILP:
        self._validate()
        problem = WarpProblem(
            stages=self._stages, num_warps=self._num_warps,
            num_tiles=self._num_tiles, num_buffers=self._num_buffers,
            deps=self._deps, edge_latency=self._edge_latency,
            stage_eligibility=self._eligibility,
            per_tile_warp_count=self._per_tile_warp_count)
        solver = WarpSchedulerMILP(problem, big_m=self._big_m)
        solver.build()
        return solver

    def solve(self, time_limit: float | None = None, solver=None) -> Schedule:
        return self.build().solve(solver=solver, time_limit=time_limit)

    def _resolve_stage(self, name: str) -> int:
        if name not in self._stage_names:
            raise KeyError(f"Unknown stage {name!r}. Available: {list(self._stage_names)}")
        return self._stage_names[name]

    def _validate(self):
        if not self._stages:
            raise ValueError("No stages defined. Use .add_stage().")
        if self._num_warps <= 0:
            raise ValueError("num_warps not set. Use .set_warps().")
        if self._num_tiles <= 0:
            raise ValueError("num_tiles not set. Use .set_tiles().")

    def __repr__(self) -> str:
        names = [s.name for s in self._stages]
        return f"Pipeline({self._name!r}, stages={names}, warps={self._num_warps}, tiles={self._num_tiles})"
