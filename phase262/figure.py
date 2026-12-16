"""Recreate the short comparison from task-level aggregate results."""

from pathlib import Path
import json
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

ROOT = Path(__file__).parent


def plot():
    pool = {t.name for t in fontManager.ttflist}
    font = next(
        (
            k
            for k in [
                "Hiragino Sans GB",
                "Noto Sans CJK SC",
                "PingFang SC",
                "Microsoft YaHei",
                "Arial Unicode MS",
            ]
            if k in pool
        ),
        None,
    )
    if not font:
        raise RuntimeError("Please install a CJK font for this optional figure.")
    mpl.rcParams.update(
        {"font.family": [font, "DejaVu Sans"], "font.size": 11, "axes.unicode_minus": False, "axes.linewidth": 0}
    )
    data = json.loads((ROOT / "recorded/panel.json").read_text())
    fg, muted, surface, line = "#142c3d", "#52677c", "#ffffff", "#dde6ec"
    green, blue, grey, amber = "#007a68", "#2960ac", "#869bac", "#aa6419"
    fig = plt.figure(figsize=(13.8, 6.1), facecolor=surface)
    fig.text(
        0.025,
        0.932,
        "ScienceWorld  ·  23 类任务，182 个全新变体",
        fontsize=19,
        weight="bold",
        color=fg,
    )
    fig.text(
        0.025,
        0.867,
        "4B 模型  /  每类任务等权  /  四种学习顺序复用相同场景",
        fontsize=11,
        color=muted,
    )
    ax = fig.add_axes([0.163, 0.245, 0.265, 0.518])
    bx = fig.add_axes([0.667, 0.245, 0.302, 0.518])
    fig.text(0.025, 0.799, "完成率（%）", fontsize=13, color=fg, weight="bold")
    fig.text(0.509, 0.799, "配对提升（百分点）", fontsize=13, color=fg, weight="bold")
    rows = [
        ("F", "冻结模型", grey),
        ("J", "单任务独立更新", grey),
        ("N", "只学动作偏好", grey),
        ("C", "条件读出", green),
        ("V", "条件读出＋估值", green),
        ("X", "删除目标任务示范", blue),
        ("H", "推理保留示范", amber),
        ("P", "推理现场规划", amber),
    ]
    for a in (ax, bx):
        a.set_facecolor(surface)
        a.set_axisbelow(True)
        a.grid(axis="x", color=line, lw=0.8)
        a.tick_params(axis="both", length=0, colors=muted, pad=8, labelsize=10)
    for i, (k, label, c) in enumerate(rows):
        z = data["metrics"][k]["macro"]
        ax.barh(i, z, color=c, height=0.47)
        ax.text(z + 0.28, i, f"{z:.2f}", color=fg, va="center", fontsize=10)
    ax.set_xlim(0, 15.8)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), [t[1] for t in rows], color=fg)
    points = [
        ("C-F", "条件读出 − 冻结模型", green),
        ("C-J", "条件读出 − 独立更新", green),
        ("X-F", "排除自身 − 冻结模型", blue),
        ("X-Z", "排除自身 − 固定偏好", blue),
        ("V-C", "叠加估值 − 条件读出", green),
        ("V-P", "叠加估值 − 现场规划", green),
    ]
    bx.axvline(0, color=muted, lw=1.2)
    for i, (k, label, c) in enumerate(points):
        mu, lo, hi = data["pairs"][k]["macro_ci"]
        bx.errorbar(
            mu, i, xerr=[[mu - lo], [hi - mu]], fmt="o", color=c, elinewidth=1.8, ms=6, capsize=4
        )
        bx.text(hi + 0.5, i, f"{mu:+.2f}", color=fg, va="center", fontsize=10)
    bx.set_xlim(-7.5, 13.0)
    bx.set_xticks([-5, 0, 5, 10])
    bx.set_ylim(len(points) - 0.5, -0.5)
    bx.set_yticks(range(len(points)), [x[1] for x in points], color=fg)
    fig.add_artist(
        plt.Line2D(
            [0.025, 0.972], [0.15, 0.15], color=line, linewidth=1.0, transform=fig.transFigure
        )
    )
    fig.text(
        0.025,
        0.09,
        "误差线为按任务配对重采样的 95% 区间。排除自身表示完全移除目标任务的训练示范，固定偏好对照也做同样移除。",
        fontsize=10,
        color=muted,
    )
    fig.text(
        0.025,
        0.035,
        "条件读出与估值在推理时均撤去教学文本。规划和检索使用额外上下文或生成量。",
        fontsize=10,
        color=muted,
    )
    fig.savefig(ROOT / "recorded/panel.png", dpi=160, facecolor=surface)
    plt.close(fig)


if __name__ == "__main__":
    plot()
