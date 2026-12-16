"""Contrast observed transfer and the incremental value of delayed weighting."""

from pathlib import Path
import json
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

BASE = Path(__file__).parent / "recorded"


def plot():
    pool = {f.name for f in fontManager.ttflist}
    font = next(
        f
        for f in [
            "Hiragino Sans GB",
            "Noto Sans CJK SC",
            "PingFang SC",
            "Microsoft YaHei",
            "Arial Unicode MS",
        ]
        if f in pool
    )
    mpl.rcParams.update({"font.family": [font, "DejaVu Sans"], "axes.unicode_minus": False})
    panel = json.loads((BASE / "panel.json").read_text())
    topics = json.loads((BASE / "topics.json").read_text())
    navy, gray, grid = "#102d3e", "#4e6476", "#dce6ea"
    teal, brown = "#007565", "#a25918"
    fig = plt.figure(figsize=(14.4, 6.55), facecolor="white")

    def put(x, y, txt, c=navy, sz=11.5, **kw):
        fig.text(x, y, txt, color=c, fontsize=sz, va="center", **kw)

    def rule(left, right, y):
        fig.add_artist(
            plt.Line2D([left, right], [y, y], lw=1, color=grid, transform=fig.transFigure)
        )

    put(
        0.028,
        0.925,
        "ScienceWorld   |   经验纠错能跨任务迁移，额外估值的收益未确定",
        sz=19,
        weight="bold",
    )
    put(
        0.028,
        0.853,
        "4B 模型    ·    训练不用标准答案    ·    评测不带历史示范    ·    任务类型等权",
        gray,
        11,
    )
    put(0.028, 0.758, "同一批场景中的比较", sz=12, weight="bold")
    put(0.384, 0.758, "完成率变化", sz=12, weight="bold")
    put(0.627, 0.758, "差值（百分点）", sz=12, weight="bold")
    put(0.822, 0.758, "差值和 95% 区间", sz=12, weight="bold")
    left, bottom, width, height = 0.553, 0.24, 0.24, 0.458
    ax = fig.add_axes([left, bottom, width, height])
    ax.set_ylim(4.5, -0.5)
    ax.set_xlim(-4, 11)
    ax.set_xticks([-4, 0, 4, 8])
    ax.tick_params(length=0, pad=6, labelsize=10, colors=gray)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="x", lw=0.8, color=grid)
    ax.axvline(0, lw=1.25, color=gray)
    rule(0.028, 0.967, 0.716)
    rule(0.028, 0.525, bottom + height * 0.4)
    rule(0.81, 0.967, bottom + height * 0.4)
    rows = [
        (panel, "C-J", "独立学习 → 跨任务纠错", "182 题"),
        (topics, "Y-F", "冻结模型 → 跨主题纠错", "240 题"),
        (topics, "Y-N", "固定偏好 → 跨主题纠错", "240 题"),
        (panel, "V-C", "跨任务纠错 → 再加估值", "182 题"),
        (topics, "W-Y", "跨主题纠错 → 再加估值", "240 题"),
    ]
    for j, (stats, contrast, label, n) in enumerate(rows):
        x, y = contrast.split("-")
        fmt = "macro" if stats is panel else "pct"
        a, b = (stats["metrics"][k][fmt] for k in (y, x))
        mu, lo, hi = stats["pairs"][contrast]["macro_ci"]
        assert abs(mu - (b - a)) < 0.001
        c = teal if j < 3 else brown
        Y = bottom + (4.5 - j) * height / 5
        put(0.028, Y, label, navy, 11.5)
        put(0.299, Y, n, gray, 10.5)
        put(0.384, Y, f"{a:.2f}% → {b:.2f}%", navy, 11.5)
        ax.errorbar(
            mu,
            j,
            xerr=[[mu - lo], [hi - mu]],
            fmt="o",
            ms=6.5,
            capsize=4.5,
            color=c,
            lw=2.1,
            elinewidth=2,
        )
        put(0.822, Y, f"{mu:+.2f}  [{lo:.2f}, {hi:.2f}]", c, 11.5)
    rule(0.028, 0.967, 0.162)
    put(
        0.028,
        0.104,
        "跨主题纠错删除了目标主题的全部训练示范。固定偏好也做相同删除，只把场景特征换成常量。",
        gray,
        10.5,
    )
    put(
        0.028,
        0.05,
        "182 题覆盖 23 类，另 240 题覆盖 15 类。区间按任务配对重采样。两批为开发评测，不能合并或直接比较绝对分数。",
        gray,
        10.5,
    )
    fig.savefig(BASE / "evidence.png", dpi=158)
    plt.close(fig)


if __name__ == "__main__":
    plot()
