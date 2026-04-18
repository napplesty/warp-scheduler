# Warp Scheduler

MILP-based optimal pipeline scheduler for warp-specialized GPU kernels.

Given a tile operation sequence (stages), warp count, and buffer depth, it automatically assigns stages to warps and finds the minimum-makespan schedule using Mixed Integer Linear Programming (MILP) with the Big-M method.

## Features

- **DAG dependencies** — arbitrary directed acyclic graphs, not just linear chains
- **Data parallelism** — split a stage across multiple warps to reduce effective duration
- **Per-tile warp count** — different tiles may use different numbers of warps for the same stage
- **Per-edge latency** — fixed communication/synchronization overhead on each dependency edge
- **Double/triple buffering** — constrain buffer reuse across tiles
- **Warp eligibility** — restrict which warps can execute which stages
- **Visualization** — matplotlib Gantt chart output

## Install

```bash
pip install -e .
```

Requires Python 3.11+.

## Quick Start

```python
from warp_scheduler import Pipeline, plot_schedule

schedule = (
    Pipeline("my_kernel")
    .add_stage("Load",    duration=2.0)
    .add_stage("Compute", duration=5.0, max_warps=2)
    .add_stage("Store",   duration=1.0)
    .set_warps(4)
    .set_tiles(6)
    .set_buffers(3)
    .add_chain("Load", "Compute", "Store", latency=0.1)
    .set_eligibility(Load=[0, 1], Compute=[1, 2], Store=[2, 3])
    .solve(time_limit=60)
)

print(schedule.summary())
print(schedule.timeline())
plot_schedule(schedule, save_path="schedule.png")
```

## Diamond DAG Example

```python
schedule = (
    Pipeline("diamond")
    .add_stage("Load",    duration=2.0)
    .add_stage("Copy",    duration=1.5, max_warps=2)
    .add_stage("Compute", duration=5.0, max_warps=2)
    .add_stage("Store",   duration=1.0)
    .set_warps(4).set_tiles(4).set_buffers(2)
    .add_dep("Load", "Copy",    latency=0.1)
    .add_dep("Load", "Compute", latency=0.1)
    .add_dep("Copy", "Store",   latency=0.05)
    .add_dep("Compute", "Store", latency=0.05)
    .set_eligibility(Load=[0], Copy=[1, 2], Compute=[1, 2], Store=[3])
    .solve()
)
```

## API Reference

### Pipeline (Builder)

| Method | Description |
|--------|-------------|
| `add_stage(name, duration, max_warps=1)` | Add a pipeline stage |
| `add_stages(*specs)` | Add multiple stages (tuples or dicts) |
| `set_warps(n)` | Total number of warps |
| `set_tiles(n)` | Number of tiles to schedule |
| `set_buffers(n)` | Buffer depth (default 2) |
| `add_dep(pred, succ, latency=0.0)` | Add a dependency edge |
| `add_chain(*names, latency=0.0)` | Add a linear chain of dependencies |
| `set_eligibility(**mapping)` | Restrict warps per stage |
| `set_per_tile_warp_count(enabled=True)` | Allow per-tile warp count selection |
| `set_big_m(m)` | Override Big-M constant |
| `solve(time_limit=None, solver=None)` | Build and solve, return `Schedule` |

### Schedule

| Attribute | Description |
|-----------|-------------|
| `makespan` | Total schedule length |
| `throughput` | tiles / makespan |
| `stage_configs` | Warp count and duration per stage |
| `assignments` | Stage-to-warp mappings |
| `operations` | Per-tile, per-stage scheduled ops |
| `summary()` | Formatted text summary |
| `timeline()` | Per-warp timeline string |

## Solver

Defaults to [HiGHS](https://highs.dev/) (open-source). Any PuLP-compatible solver can be used:

```python
import pulp
schedule = pipeline.solve(solver=pulp.GUROBI_CMD(msg=1, timeLimit=60))
```

## License

MIT
