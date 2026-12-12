"""Render the preregistered comparisons from anonymous measurements (matplotlib)."""
from pathlib import Path
import json
from matplotlib import use
use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter,MultipleLocator
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
S=json.loads((HERE/"recorded"/"summary.json").read_text())
used=S["usage"]
g=S["summary"]["joint"]
base="#182C41"
faint="#506579"
colors={"long":"#275995","short":"#AB5417","restore":"#007760","random":"#797583"}
names={"long":"始终长目录","short":"始终短请求","restore":"按分差恢复","random":"随机恢复"}
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
   "axes.spines.bottom":False,"axes.axisbelow":True,"font.size":11,"text.color":base,"axes.labelcolor":faint,
   "axes.unicode_minus":False,"xtick.color":faint,"ytick.color":faint})
available={v.name for v in font_manager.fontManager.ttflist}
for f in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Source Han Sans SC","Microsoft YaHei","WenQuanYi Zen Hei"):
    if f in available:
        plt.rcParams["font.family"]=f
        break
else:
    raise RuntimeError("A CJK font is required.")
fig=plt.figure(figsize=(12,6.1),facecolor="white")
fig.text(.055,.914,"让不确定的请求再读一次目录",fontsize=21,weight="bold")
fig.text(.056,.850,"同一批 924 条开发请求，连续 7 个学习时点。每个时点只允许 184 条重新调用。",fontsize=12,color=faint)
fig.add_artist(Line2D([.055,.944],[.812,.812],lw=1,color="#C9D7E1"))
fig.text(.056,.746,"两版分派都正确的比例",fontsize=14,weight="bold")
fig.text(.570,.746,"7 个时点累计部署前向时间",fontsize=14,weight="bold")
left=fig.add_axes([.094,.275,.396,.385])
right=fig.add_axes([.675,.275,.245,.385])
for ax in (left,right):
    ax.tick_params(length=0,pad=7)
left.grid(axis="y",color="#E1E9EE",linewidth=1)
left.set_xlim(.8,7.2)
left.set_ylim(69,91)
left.set_xticks(range(1,8))
left.set_yticks([70,75,80,85,90])
left.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:.0f}%"))
left.set_xlabel("已学习的批次",labelpad=7)
lines={}
for k,marker in (("random","x"),("short","s"),("long","^"),("restore","o")):
    vals=[100*q["joint"][k]/924 for q in S["by_time"]]
    lines[k],=left.plot(range(1,8),vals,color=colors[k],marker=marker,
                 markersize=5.7,lw=2.6 if k=="restore" else 1.8,
                 ls="--" if k=="random" else "-",label=names[k])
order=("long","restore","random","short")
right.set_xlim(0,165)
right.set_ylim(-.6,3.6)
right.set_yticks([3,2,1,0],labels=[names[a] for a in order])
right.set_xticks([0,50,100,150])
right.grid(axis="x",color="#E1E9EE",linewidth=.9)
right.set_xlabel("秒",labelpad=7)
for i,a in enumerate(order):
    value=used[a]["seconds"]
    right.barh(3-i,value,color=colors[a],height=.50)
    right.text(value+3,3-i,f"{value:.1f}",va="center",fontsize=11)
fig.legend(handles=[lines[a] for a in order],ncol=4,bbox_to_anchor=(.50,.10),loc="lower center",
           frameon=False,handlelength=2.3,columnspacing=2.0,fontsize=11)
fig.text(.055,.056,"阶段 64   /   BANKING77 训练分区留出数据。恢复组包含两次模型调用，未计学习、分差排序与离线评分。",color=faint,fontsize=9.8)
fig.savefig(HERE/"deployment.png",dpi=150,facecolor="white")
