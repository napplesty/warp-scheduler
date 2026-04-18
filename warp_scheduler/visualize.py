import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from .model import Schedule


def plot_schedule(
    schedule: Schedule,
    stage_colors: dict[str, tuple] | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: str | None = None,
    show: bool = True,
) -> plt.Figure:
    warps = sorted({op.warp_idx for op in schedule.operations})
    stages = sorted({op.stage_name for op in schedule.operations})

    if stage_colors is None:
        cmap = plt.cm.Set2
        stage_colors = {name: cmap(i / max(len(stages), 1))
                        for i, name in enumerate(stages)}

    if figsize is None:
        figsize = (14, max(2.5, 1.5 + len(warps) * 0.8))

    fig, ax = plt.subplots(figsize=figsize)

    for op in schedule.operations:
        color = stage_colors.get(op.stage_name, "gray")
        ax.barh(op.warp_idx, op.end - op.start, left=op.start,
                height=0.6, color=color, edgecolor="black", linewidth=0.5)
        if op.end - op.start > schedule.makespan * 0.03:
            ax.text((op.start + op.end) / 2, op.warp_idx, f"T{op.tile}",
                    ha="center", va="center", fontsize=7)

    ax.set_yticks(warps)
    ax.set_yticklabels([f"Warp {w}" for w in warps])
    ax.set_xlabel("Time")
    ax.set_title(f"Makespan={schedule.makespan:.2f}  |  Throughput={schedule.throughput:.4f} tiles/t")
    ax.invert_yaxis()

    handles = [mpatches.Patch(color=stage_colors[s], label=s) for s in stages]
    ax.legend(handles=handles, loc="upper right")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()

    return fig
