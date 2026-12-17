"""Draw learning and retention trajectories from the published summary."""

from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

out = Path(__file__).resolve().parent / "recorded"
ink = "#132d43"
muted = "#546c7b"
light = "#dce6ea"
orange = "#b5521e"
teal = "#007871"


def chart(summary, path):
    stages = summary["points"]
    points = {k: np.r_[np.array(s["correct"]) * 100 / 320, s["macro"]] for k, s in stages.items()}
    first = np.vstack([points[t] for t in ("s0", "a", "b", "c")])
    second = np.vstack([points[t] for t in ("s0", "a", "be", "ce")])
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "ytick.color": muted,
            "xtick.color": muted,
            "font.size": 10,
            "axes.titlecolor": ink,
        }
    )
    fig = plt.figure(figsize=(13.5, 7.15), facecolor="white")
    fig.text(0.052, 0.938, "MedMCQA   /   Sequential self-training", size=21, weight="bold")
    fig.text(
        0.053,
        0.89,
        "Qwen3-4B-Instruct-2507     •     320 held-out questions per subject     •     one training order",
        color=muted,
        fontsize=11,
    )
    tracks = [(first, orange, "o", "LoRA"), (second, teal, "s", "LoRA + EWC")]
    handles = [
        Line2D([], [], color=c, marker=m, lw=2.2, ms=6, label=text) for _, c, m, text in tracks
    ]
    handles.append(Line2D([], [], color="#8a9faa", ls="--", lw=1.3, label="Frozen"))
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.979, 0.991),
        borderaxespad=1.8,
        handlelength=1.9,
        columnspacing=1.3,
    )
    for j, subject in enumerate(("Anatomy", "Biochemistry", "Dental", "All subjects")):
        ax = fig.add_axes([0.056 + 0.243 * j, 0.535, 0.195, 0.258])
        ax.set_title(subject, loc="left", fontsize=13, weight="bold", pad=10)
        if j < 3:
            ax.axvspan(j, j + 1, color="#e9f3f3", zorder=-3)
        ax.axhline(first[0, j], color="#8a9faa", ls="--", lw=1.2, zorder=1)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=light, lw=0.75)
        ax.plot([0, 1], first[:2, j], marker="o", lw=2.1, color=ink, ms=5.5)
        for trajectory, color, marker, _ in tracks:
            ax.plot(
                [1, 2, 3],
                trajectory[1:, j],
                marker=marker,
                lw=2.2,
                color=color,
                markerfacecolor="white" if marker == "s" else color,
                markevery=[1, 2],
                markeredgewidth=1.7,
                ms=5.2,
            )
        ax.set_xticks([0, 1, 2, 3], ["Start", "A", "B", "D"])
        ax.tick_params(length=0, pad=5)
        y = np.r_[first[:, j], second[:, j]]
        span = max(np.ptp(y), 4)
        ax.set_ylim(
            np.mean([y.min(), y.max()]) - 0.73 * span, np.mean([y.min(), y.max()]) + 0.73 * span
        )
        ax.set_xlim(-0.12, 3.15)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        for edge in ax.spines.values():
            edge.set_visible(False)
        if j == 0:
            ax.set_ylabel("Accuracy (%)", color=muted)
    fig.text(
        0.055,
        0.434,
        "A = after Anatomy     B = after Biochemistry     D = after Dental     •     Shading marks each subject’s own training block. Each panel has its own scale.",
        fontsize=9.8,
        color=muted,
    )
    fig.add_artist(Line2D([0.052, 0.963], [0.404, 0.404], transform=fig.transFigure, color=light))
    fig.text(0.052, 0.345, "Effect of EWC", weight="bold", fontsize=15)
    fig.text(0.052, 0.296, "Percentage points vs. ordinary LoRA", fontsize=10, color=muted)
    fig.text(0.052, 0.250, "Positive values favor EWC.", fontsize=10, color=muted)
    fig.text(0.052, 0.205, "Bars show paired 95% intervals.", fontsize=10, color=muted)
    comp = summary["comparison"]
    rows = [
        ("Final, all subjects", comp["terminal"]),
        ("Final, first two", comp["terminal_old"]),
        ("Less forgetting", comp["less_forgetting"]),
        ("Final, Dental", comp["terminal_per_subject"][2]),
    ]
    ax = fig.add_axes([0.49, 0.13, 0.268, 0.22])
    bound = np.ceil(max(abs(r[v]) for _, r in rows for v in ["low", "high"]))
    lim = max(2, bound) * 1.12
    ax.axvline(0, color="#8b9fa9", lw=1.2, ls="--")
    for i, (_, rec) in enumerate(rows):
        slope = rec["pp"]
        ax.plot([rec["low"], rec["high"]], [i, i], color=ink, lw=1.8, solid_capstyle="round")
        ax.scatter(
            [slope], [i], color=teal if slope >= 0 else orange, zorder=3, s=46, edgecolor="white"
        )
        ax.text(
            1.08,
            i,
            f"{slope:+.2f}    [{rec['low']:+.2f}, {rec['high']:+.2f}]",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=10,
        )
    ax.set_xlim(-lim, lim)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), [k for k, _ in rows])
    ax.set_xticks([-bound, 0, bound])
    ax.tick_params(length=0, pad=5)
    for edge in ax.spines.values():
        edge.set_visible(False)
    fig.text(
        0.052,
        0.039,
        "Forgetting = score just after learning each of the first two subjects minus its final score, averaged across those subjects.",
        fontsize=9.4,
        color=muted,
    )
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    chart(json.loads((out / "summary.json").read_text()), out / "trajectory.png")
