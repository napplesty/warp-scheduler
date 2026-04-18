from dataclasses import dataclass, field
from typing import List, Dict, Tuple


@dataclass
class Stage:
    name: str
    duration: float          # base duration with 1 warp
    max_warps: int = 1       # data-parallel warps per tile (duration / max_warps)


@dataclass
class WarpProblem:
    stages: List[Stage]
    num_warps: int
    num_tiles: int
    num_buffers: int = 2
    # stage_idx -> list of eligible warp indices; empty = all warps
    stage_eligibility: Dict[int, List[int]] = field(default_factory=dict)
    # edges as (pred_idx, succ_idx); empty = auto linear chain
    deps: List[Tuple[int, int]] = field(default_factory=list)
    # per-edge latency: (pred_idx, succ_idx) -> float
    edge_latency: Dict[Tuple[int, int], float] = field(default_factory=dict)
    per_tile_warp_count: bool = False

    @property
    def num_stages(self) -> int:
        return len(self.stages)

    @property
    def resolved_deps(self) -> List[Tuple[int, int]]:
        if self.deps:
            return self.deps
        return [(i, i + 1) for i in range(self.num_stages - 1)]


@dataclass
class StageConfig:
    stage_idx: int
    stage_name: str
    warps_per_tile: int
    base_duration: float
    effective_duration: float


@dataclass
class Assignment:
    stage_idx: int
    stage_name: str
    warp_idx: int


@dataclass
class ScheduledOp:
    tile: int
    stage_idx: int
    stage_name: str
    warp_idx: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Schedule:
    stage_configs: List[StageConfig]
    assignments: List[Assignment]
    operations: List[ScheduledOp]
    makespan: float
    throughput: float

    def summary(self) -> str:
        lines = [
            f"Makespan:   {self.makespan:.2f}",
            f"Throughput: {self.throughput:.4f} tiles/t",
            "",
            "Stage configuration:",
        ]
        for sc in self.stage_configs:
            if sc.warps_per_tile > 1:
                dp = f"({sc.warps_per_tile} warps, {sc.base_duration:.1f}/{sc.warps_per_tile} = {sc.effective_duration:.2f})"
            else:
                dp = f"(1 warp, {sc.effective_duration:.2f})"
            lines.append(f"  Stage {sc.stage_idx} ({sc.stage_name:>10s}) {dp}")
        lines += ["", "Warp usage:"]
        for a in sorted(self.assignments, key=lambda a: (a.stage_idx, a.warp_idx)):
            lines.append(f"  Stage {a.stage_idx} ({a.stage_name:>10s}) -> Warp {a.warp_idx}")
        return "\n".join(lines)

    def timeline(self) -> str:
        warps: Dict[int, List[ScheduledOp]] = {}
        for op in self.operations:
            warps.setdefault(op.warp_idx, []).append(op)
        lines = []
        for w in sorted(warps):
            ops = sorted(warps[w], key=lambda o: o.start)
            segs = [f"[{o.start:6.1f}-{o.end:6.1f}] T{o.tile}:{o.stage_name[:3]}"
                    for o in ops]
            lines.append(f"Warp {w}: " + "  ".join(segs))
        return "\n".join(lines)
