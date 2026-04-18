"""Basic pipeline using the fluent Builder API."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_scheduler import Pipeline, plot_schedule


def main():
    schedule = (
        Pipeline("basic")
        .add_stages(
            ("Load",    2.0),
            ("Compute", 5.0),
            ("Store",   1.0),
        )
        .set_warps(4)
        .set_tiles(6)
        .set_buffers(3)
        .add_chain("Load", "Compute", "Store", latency=0.1)
        .solve(time_limit=60)
    )

    print(schedule.summary())
    print()
    print(schedule.timeline())
    plot_schedule(schedule, save_path="schedule_gantt.png")


if __name__ == "__main__":
    main()
