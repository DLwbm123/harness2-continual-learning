"""Show which ScienceWorld topics contribute to the same 92-scene starting score."""

from pathlib import Path
from collections import Counter
import json
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap


def plot():
    base = Path(__file__).parent / "recorded"
    d = json.loads((base / "planning.json").read_text())
    topics = json.loads((base / "topics_map.json").read_text())
    sizes = Counter(topics.values())
    assert set(d["counts"]) == set(topics) and len(topics) == 23
    fonts = {f.name for f in fontManager.ttflist}
    names = [
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "PingFang SC",
        "Microsoft YaHei",
        "Arial Unicode MS",
    ]
    font = next(f for f in names if f in fonts)
    mpl.rcParams.update({"font.family": [font, "DejaVu Sans"]})
    ink, gray, rule = "#112f3f", "#496374", "#d7e4e9"
    cmap = LinearSegmentedColormap.from_list("rate", ["#ecf7f6", "#77c9ba", "#006057"])
    columns = [
        ("Biology", "寿命比较"),
        ("Forces", "斜面"),
        ("Electricity", "电学"),
        ("Classification", "分类"),
        ("Measurement", "测量"),
        ("Matter", "物态"),
        ("Chemistry", "混色"),
    ]
    rows = [
        ("F", "直接命令"),
        ("C", "直接命令 + 纠错"),
        ("P", "现场规划"),
        ("A", "现场规划复测"),
        ("PC", "规划 + 纠错"),
        ("PN", "规划 + 固定偏好"),
        ("PS", "规划 + LoRA"),
        ("PSg", "规划 + LoRA + 原纠错"),
        ("PSu", "规划 + LoRA + 重估纠错"),
    ]
    fig = plt.figure(figsize=(13.9, 8.35), facecolor="white")

    def put(x, y, text, size=12, color=ink, ha="left", bold=False):
        fig.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            ha=ha,
            va="center",
            weight="bold" if bold else "normal",
        )

    def line(y):
        fig.add_artist(
            plt.Line2D([0.033, 0.967], [y, y], color=rule, lw=1, transform=fig.transFigure)
        )

    put(0.033, 0.937, "4B 先规划再行动，17 次成功里有 15 次来自寿命比较和斜面", 19, bold=True)
    put(
        0.033,
        0.877,
        "ScienceWorld    /    23 类任务，每类 4 个新留出场景    /    各列为任务完成率（%）",
        12,
        gray,
    )
    start, step = 0.407, 0.0855
    put(0.033, 0.798, "执行方式", 12, bold=True)
    put(0.287, 0.798, "总体", 12, ha="center", bold=True)
    put(0.287, 0.763, "92 题", 10, gray, "center")
    for j, (topic, label) in enumerate(columns):
        x = start + j * step
        put(x, 0.798, label, 12, ha="center", bold=True)
        put(x, 0.763, f"{4 * sizes[topic]} 题", 10, gray, "center")
    line(0.735)
    for i, (k, name) in enumerate(rows):
        y = 0.696 - i * 0.059 - (0.017 if i >= 2 else 0) - (0.017 if i >= 6 else 0)
        info = d["metrics"][k]
        if i in (2, 6):
            line(y + 0.038)
        put(0.033, y, name, 11.8, bold=k == "P")
        put(0.287, y, f"{info['pct']:.2f}", 12.5, ha="center", bold=True)
        avg = 0
        for j, (topic, label) in enumerate(columns):
            x = start + j * step
            v = info["by_topic"][topic]
            avg += v * sizes[topic] / 23
            fill = cmap(min(1.0, v / 75)) if v else "#f1f4f6"
            fig.add_artist(
                Rectangle(
                    (x - 0.041, y - 0.027),
                    0.082,
                    0.054,
                    facecolor=fill,
                    edgecolor="none",
                    transform=fig.transFigure,
                )
            )
            col = "white" if v >= 50 else (ink if v else "#7b8b95")
            put(x, y, ("%.2f" % v).rstrip("0").rstrip(".") if v else "0", 11.5, col, "center")
        assert abs(avg - info["pct"]) < 0.001
    line(0.148)
    put(
        0.033,
        0.102,
        "现场规划从 7/92 提高到 17/92，复测与加纠错都为 18/92。物态和混色共 24 题，所有分支都未完成。",
        11,
        gray,
    )
    put(
        0.033,
        0.054,
        "末三行按同一批场景的两条学习顺序平均。颜色越深，完成率越高。这里只比较相同的训练分区留出题。",
        11,
        gray,
    )
    fig.savefig(base / "ability.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
