"""Multi-warp + data parallelism using the fluent Builder API."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_scheduler import Pipeline, plot_schedule


def main():
    schedule = (
        Pipeline("data_parallel")
        .add_stage("Load",    duration=2.0)
        .add_stage("Compute", duration=5.0, max_warps=2)
        .add_stage("Store",   duration=1.0)
        .set_warps(4)
        .set_tiles(4)
        .set_buffers(3)
        .add_dep("Load", "Compute", latency=0.1)
        .add_dep("Compute", "Store", latency=0.1)
        .set_eligibility(Load=[0, 1], Compute=[1, 2], Store=[2, 3])
        .solve(time_limit=30)
    )

    print(schedule.summary())
    print()
    print(schedule.timeline())
    plot_schedule(schedule, save_path="schedule_data_parallel.png")


if __name__ == "__main__":
    main()
