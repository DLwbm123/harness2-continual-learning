"""Paired results after historical teaching is switched off."""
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
fig=plt.figure(figsize=(13.6,7.3))
def text(x,y,s,fs=11,col=ink,bold=False,ha="left"):
    fig.text(x,y,s,fontsize=fs,color=col,fontweight="bold" if bold else "normal",va="center",ha=ha)
def line(x1,y1,x2,y2):
    fig.add_artist(Line2D([x1,x2],[y1,y2],transform=fig.transFigure,lw=.9,color=hair))
text(.036,.925,"旧经验撤掉后，准确率接近普通学习",19,bold=True)
text(.036,.855,"两组各 8 项操作，合计 448 段新对话。每段的所有轮次和必填字段均判断正确才得分。",11.5,grey)
for j,name in enumerate(("主组","复核组")):
    x=.796+.097*j
    fig.add_artist(Line2D([x],[.925],marker=("o","D")[j],ms=7,ls="none",color=colors[j],transform=fig.transFigure))
    text(x+.013,.925,name,col=colors[j])
line(.036,.799,.964,.799)
line(.036,.158,.964,.158)
line(.455,.208,.455,.737)
text(.036,.731,"无 GT 的最终整段正确率",13.8,bold=True)
text(.036,.667,"同一批留出对话，两组得分等权平均",10.8,grey)
left=[("direct","直接教学"),("lagged_raw","延迟教学"),("rank_raw","延迟后只按 R/P 排序"),
      ("lagged_safe","延迟后只过滤证据"),("random","过滤后等量随机"),
      ("joint","过滤与 R/P 双门槛"),("base","普通学习")]
for i,(k,label) in enumerate(left):
    v=sum(g["N"]["final"]["scores"][k]/2 for g in groups)
    y=.592-i*.061
    if k=="joint":
        fig.add_artist(Rectangle((.033,y-.03),.404,.06,transform=fig.transFigure,fc="#E5F2F2",ec="none",zorder=-2))
    text(.04,y,label,10.9,bold=k in ("base","joint"))
    fig.add_artist(Rectangle((.218,y-.009),.14,.018,transform=fig.transFigure,fc="#E6ECEF",ec="none"))
    fig.add_artist(Rectangle((.218,y-.009),.14*v/100,.018,transform=fig.transFigure,
                             fc=ink if k=="base" else ("#0D7571" if k=="joint" else "#88A3B3"),ec="none"))
    text(.426,y,f"{v:.2f}%",11.2,ink,bold=k in ("base","joint"),ha="right")
text(.48,.731,"联合教学相对普通学习的增量",13.8,bold=True)
text(.48,.667,"百分点，横线为按任务配对重抽的 95% 区间",10.8,grey)
ax=fig.add_axes([.643,.257,.234,.363])
ax.set(xlim=(-1.2,.44),ylim=(-.55,2.55))
ax.set_xticks([-1,-.5,0,.4],["−1.0","−0.5","0","+0.4"])
ax.set_yticks([2,1,0],["无 GT","历史和筛选有 GT","拟合也加入 GT"],fontsize=10.9)
ax.spines[:].set_visible(False)
ax.tick_params(axis="both",length=0,pad=7)
ax.grid(axis="x",lw=.85,color=hair)
ax.axvline(0,color=grey,lw=1.1)
for i,k in enumerate(("N","S","G")):
    for j,g in enumerate(groups):
        v,l,r=g[k]["final"]["over"]["base"]["ci"]
        y=2-i+.15-j*.30
        ax.plot([l,r],[y,y],lw=2,color=colors[j],solid_capstyle="round")
        ax.scatter([v],[y],s=47,color=colors[j],marker=("o","D")[j],lw=.7,edgecolor="white",zorder=4)
        ax.text(.53,y,f"{v:+.2f}".replace("-","−"),va="center",color=colors[j],fontsize=11.2)
text(.036,.105,"直接教学从第 2 项开始，延迟与筛选分支从第 5 项开始。所有方法在答题时只使用中性特征和拟合后的读出。",10.5,grey)
text(.036,.055,"普通学习与联合教学使用相同的拟合监督条件。每组 64 种顺序重复使用同一批题，先按对话合并，再等权汇总各项。",10.5,grey)
fig.savefig(HERE/"effects.png",dpi=115,facecolor="white")
plt.close(fig)
