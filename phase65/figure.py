"""Plot arrivals before their receipt next to the same held-out questions after each update."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE=Path(__file__).resolve().parent
s=json.loads((HERE/"recorded"/"summary.json").read_text())
fonts={f.name for f in font_manager.fontManager.ttflist}
font=next(x for x in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Source Han Sans SC","Microsoft YaHei") if x in fonts)
ink="#142C42"
notes="#52687D"
settings={"frozen":("#28507C","o","冻结模型"),"adaptive":("#C64C1A","s","局部近邻接管"),
          "anchor":("#007762","^","固定兼容项"),"full":("#807B91","x","跨版本全部重判")}

plt.rcParams.update({"font.family":font,"text.color":ink,"axes.labelcolor":notes,
                     "axes.axisbelow":True,"xtick.color":notes,"ytick.color":notes,"font.size":11})
fig=plt.figure(figsize=(12.6,6.2))
fig.text(.055,.913,"仅看学习结束时的得分，会漏掉新任务上的回退",fontsize=20,weight="bold")
fig.text(.055,.847,"先连续接收 7 组互不重合的意图，再打乱顺序重访各组。两张图都按精确意图评分。",fontsize=12,color=notes)
fig.add_artist(Line2D([.054,.945],[.805,.805],lw=1,color="#CBDAE5"))
lines={}
for k,(left,title,blocks) in enumerate(((.085,"每批到达时，先交付再学",s["history"]),
                                     (.563,"更新后，在固定的 924 条上复核",[v["all"] for v in s["dev"]["series"]]))):
    fig.text(left,.738,title,fontsize=14,weight="bold")
    ax=fig.add_axes([left,.24,.375,.434])
    ax.spines[:].set_visible(False)
    ax.set_xlim(.5,14.5)
    ax.set_ylim(-3,105)
    ax.set_xticks(range(1,15))
    ax.set_yticks(range(0,101,25))
    ax.yaxis.set_major_formatter(PercentFormatter(100,0))
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="y",color="#D9E5EE")
    ax.axvspan(.5,7.5,color="#FFF2E9",alpha=.75,zorder=-2)
    ax.axvline(7.5,color="#DEB79C",lw=1,ls="--")
    ax.text(4,95,"新意图",ha="center",fontsize=10,color="#8F401E")
    ax.text(11,95,"旧意图重访",ha="center",fontsize=10,color=notes)
    for a in ("full","anchor","frozen","adaptive"):
        color,marker,label=settings[a]
        vals=[100*b["fine"][a]/b["n"] for b in blocks]
        lines[a],=ax.plot(range(1,15),vals,color=color,marker=marker,
                          markersize=4.8,linewidth=2.3 if a=="adaptive" else 1.65,
                          ls="--" if a=="full" else "-",label=label)
fig.legend(handles=[lines[k] for k in settings],loc="lower center",bbox_to_anchor=(.50,.087),
           ncol=4,frameon=False,columnspacing=2.2)
fig.text(.055,.047,"阶段 65   /   BANKING77 开发流。横轴为批次。首批共享冻结判断。此轮首版路由与任务分组有相关性，另以独立重排复核。",fontsize=9.8,color=notes)
fig.savefig(HERE/"arrival.png",dpi=140,facecolor="white")
