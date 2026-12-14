"""A fixed-scale summary of the two cohorts and the one-time intervention."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
results=json.loads((HERE/"recorded"/"summary.json").read_text())
groups=[results[str(c)] for c in (0,1)]
families={v.name for v in font_manager.fontManager.ttflist}
face=next((s for s in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei") if s in families),"sans-serif")
ink,grey,hair="#102D42","#4B6476","#DBE4E8"
colors=("#006561","#9A451B")
plt.rcParams.update({"font.family":[face,"DejaVu Sans"],"axes.unicode_minus":False,"text.color":ink,
                     "xtick.color":grey,"ytick.color":ink})
fig=plt.figure(figsize=(13.6,6.9))
def text(x,y,s,fs=11,col=ink,bold=False,ha="left"):
    fig.text(x,y,s,fontsize=fs,color=col,fontweight="bold" if bold else "normal",va="center",ha=ha)
def line(x1,y1,x2,y2):
    fig.add_artist(Line2D([x1,x2],[y1,y2],transform=fig.transFigure,lw=.9,color=hair))
text(.036,.923,"撤掉旧经验后，无 GT 的两组表现都下降",19,bold=True)
text(.036,.854,"任务为判断对话中哪些必填信息已经提供。所有轮次、所有字段都正确才计为整段正确。",11.5,grey)
for j,name in enumerate(("主组","复核组")):
    x=.80+.09*j
    fig.add_artist(Line2D([x],[.921],marker=("o","D")[j],ms=7,ls="none",color=colors[j],transform=fig.transFigure))
    text(x+.013,.92,name,col=colors[j])
line(.036,.795,.965,.795)
line(.036,.166,.965,.166)
line(.44,.222,.44,.735)
text(.036,.727,"连续学习八项任务后",14,bold=True)
text(.036,.659,"两处均关闭 J00 与仅训练时打开 J10",11,grey)
for x,t in zip((.04,.155,.232,.312,.394),("监督","组别","J00","J10","差值")):
    text(x,.58,t,10.8,grey,ha="center" if x>.2 else "left")
for i,m in enumerate(("N","G")):
    for j,g in enumerate(groups):
        y=.5-.092*(i*2+j)
        d=g[m]["final"]
        if not i:
            fig.add_artist(Rectangle((.034,y-.046),.394,.092,transform=fig.transFigure,fc="#F0F5F6",ec="none",zorder=-1))
        line(.034,y+.046,.428,y+.046)
        text(.04,y,("无 GT","有 GT")[i])
        text(.155,y,("主组","复核组")[j],col=colors[j])
        for x,k in ((.232,"J00"),(.312,"J10")):
            text(x,y,f"{d['values'][k]:.2f}%",11.2,ha="center")
        text(.394,y,f"{d['withdrawn']['ci'][0]:+.2f}".replace("-","−"),11.6,colors[j],True,"center")
text(.472,.727,"只教一次，影响能持续多久？",14,bold=True)
text(.472,.659,"无 GT，答题时一律关闭经验。与同顺序、从未调用的对照相减。",10.7,grey)
labels=("刚学完","后续三次更新","整条流结束","下一项学习前","更早任务最终")
metrics=("now","after3","end","next_untrained","earlier_tasks_at_end")
ax=fig.add_axes([.612,.245,.26,.36])
ax.set(xlim=(-45,3),ylim=(-.55,4.55))
ax.set_xticks([-40,-30,-20,-10,0],["−40","−30","−20","−10","0"])
ax.set_yticks([4,3,2,1,0],labels,fontsize=10.8)
ax.spines[:].set_visible(False)
ax.tick_params(axis="both",length=0,pad=7)
ax.grid(axis="x",lw=.8,color=hair)
ax.axvline(0,color=grey,lw=1)
for i,k in enumerate(metrics):
    for j,g in enumerate(groups):
        v,l,r=g["N"]["once"][k]["ci"]
        y=4-i+.16-j*.32
        ax.plot([l,r],[y,y],lw=2,color=colors[j],solid_capstyle="round")
        ax.scatter([v],[y],s=46,color=colors[j],marker=("o","D")[j],lw=.7,edgecolor="white",zorder=4)
        ax.text(5.1,y,f"{v:+.2f}".replace("-","−"),va="center",color=colors[j],fontsize=10.8)
text(.036,.109,"差值以百分点计。右图横线为按任务配对重抽的 95% 区间，前三行均测受教任务。每组 256 段留出对话，64 种顺序重复使用。",10.6,grey)
text(.036,.058,"有 GT 时用训练标注估计历史偏差，拟合目标各半采用真实标签和辅助监督。仅更新共享读出，冻结模型主干。",10.6,grey)
fig.savefig(HERE/"effects.png",dpi=125,facecolor="white")
plt.close(fig)
