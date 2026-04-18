"""Diamond DAG pipeline example.

    Load
   /    \\
Copy   Compute
   \\    /
   Store
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_scheduler import Pipeline, plot_schedule


def main():
    schedule = (
        Pipeline("diamond")
        .add_stage("Load",    duration=2.0)
        .add_stage("Copy",    duration=1.5, max_warps=2)
        .add_stage("Compute", duration=5.0, max_warps=2)
        .add_stage("Store",   duration=1.0)
        .set_warps(4)
        .set_tiles(4)
        .set_buffers(2)
        .add_dep("Load", "Copy", latency=0.1)
        .add_dep("Load", "Compute", latency=0.1)
        .add_dep("Copy", "Store", latency=0.05)
        .add_dep("Compute", "Store", latency=0.05)
        .set_eligibility(Load=[0], Copy=[1, 2], Compute=[1, 2], Store=[3])
        .solve(time_limit=30)
    )

    print(schedule.summary())
    print()
    print(schedule.timeline())
    plot_schedule(schedule, save_path="schedule_diamond.png")


if __name__ == "__main__":
    main()
