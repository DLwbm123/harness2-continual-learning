"""Matched short and long histories, using only aggregate per-task counts."""

from pathlib import Path
import json, numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

base = Path(__file__).parent / "recorded"


def paired(data, arm):
    samples = []
    for n in [0, 2]:
        seq = data["orders"][n]
        assert seq == data["orders"][n + 1][::-1] and len(seq) == 23
        for i, k in enumerate(seq):
            if i == 11:
                continue
            g = data["by_task"][k]
            cell = np.asarray([g["correct"][arm + str(j)][n : n + 2] for j in range(3)])
            samples.append(cell[:, :: 1 if i < 11 else -1] / g["n"])
    assert len(samples) == 44
    points = np.mean(samples, axis=0) * 100
    diff = points[:, 1] - points[:, 0]
    group = data["curve"][arm]
    assert np.allclose(
        diff, [group[k][0] for k in ("pre_late", "mid_late", "full_late")], atol=0.00001
    )
    return points


def plot():
    fonts = {q.name for q in fontManager.ttflist}
    font = next(
        v
        for v in [
            "Hiragino Sans GB",
            "Noto Sans CJK SC",
            "PingFang SC",
            "Microsoft YaHei",
            "Arial Unicode MS",
        ]
        if v in fonts
    )
    mpl.rcParams.update({"font.family": [font, "DejaVu Sans"], "axes.unicode_minus": False})
    data = json.loads((base / "curve.json").read_text())
    navy, muted, grid, short, long = "#142c3d", "#52677c", "#dfe8ec", "#3365ab", "#007a68"
    fig = plt.figure(figsize=(13.8, 6.15), facecolor="white")

    def txt(x, y, text, size=11, color=navy, **kwargs):
        fig.text(x, y, text, fontsize=size, color=color, **kwargs)

    txt(0.034, 0.914, "ScienceWorld   |   历史更长时，学新任务的起点更高", 18, weight="bold")
    txt(
        0.034,
        0.849,
        "同一任务分别出现在前半程和后半程。每个点都在相同的开发场景上评测。",
        11,
        muted,
    )
    for x0, c, label in [(0.726, short, "较早遇到"), (0.855, long, "较晚遇到")]:
        fig.add_artist(
            plt.Line2D([x0, x0 + 0.026], [0.924, 0.924], lw=2.7, color=c, transform=fig.transFigure)
        )
        txt(x0 + 0.034, 0.914, label, 11, c)
    for arm, dx, title in [("C", 0.0, "等权条件读出"), ("V", 0.489, "条件读出＋估值")]:
        pts = paired(data, arm)
        mu, lo, hi = data["curve"][arm]["later_extra_full"]
        mu = mu if abs(mu) > 1e-8 else 0.0
        txt(0.036 + dx, 0.758, title, 13, weight="bold")
        txt(0.458 + dx, 0.758, "完成率（%）", 10, muted, ha="right")
        ax = fig.add_axes([0.073 + dx, 0.335, 0.372, 0.379])
        ax.set_xlim(-0.22, 2.22)
        ax.set_ylim(7.5, 13.48)
        ax.set_yticks([8, 9, 10, 11, 12, 13])
        ax.set_xticks([0, 1, 2], ["学习前", "学一例", "学两例"])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, labelsize=10, labelcolor=muted, pad=6)
        ax.grid(axis="y", lw=0.85, color=grid)
        for j, c in enumerate([short, long]):
            ax.plot(
                [0, 1, 2],
                pts[:, j],
                lw=2.4,
                color=c,
                marker="o",
                markersize=7,
                markeredgecolor="white",
            )
            for i, y in enumerate(pts[:, j]):
                ax.text(
                    i,
                    y + (0.30 if j else -0.30),
                    f"{y:.2f}",
                    color=c,
                    ha="center",
                    va="bottom" if j else "top",
                    fontsize=11,
                    bbox=dict(fc="white", ec="none", pad=0.6),
                )
        txt(
            0.036 + dx,
            0.214,
            f"两例学习增量之差   {mu:+.2f} 点" if mu else "两例学习增量之差   0.00 点",
            12,
            navy,
            weight="bold",
        )
        txt(0.458 + dx, 0.214, f"95% 区间  [{lo:.2f}, {hi:.2f}]", 10, muted, ha="right")
    fig.add_artist(
        plt.Line2D([0.034, 0.964], [0.164, 0.164], color=grid, lw=1, transform=fig.transFigure)
    )
    txt(
        0.034,
        0.103,
        "学习增量 = 学两例后的完成率 − 学习前的完成率。右图中，两组都提高了约 0.68 个百分点。",
        10.4,
        muted,
    )
    txt(
        0.034,
        0.048,
        "两次洗牌各与其反向顺序配对，排除正中间位置。共 44 个任务位置对，按任务重采样。纵轴从 7.5% 起。",
        10.4,
        muted,
    )
    fig.savefig(base / "trajectory.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
