"""Plot prequential comparisons using the public records. Run with Matplotlib and a CJK font."""
from diagnose import breakdown
from plan86 import HERE
from matplotlib import use
use("Agg")
from matplotlib import font_manager,pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import json

s=json.loads((HERE/"recorded"/"summary.json").read_text())["worlds"]
history=breakdown()
fonts={q.name for q in font_manager.fontManager.ttflist}
font=next(f for f in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Source Han Sans SC") if f in fonts)
ink="#162D43"
gray="#506476"
teal="#0F746F"
orange="#9E4622"
muted="#DCE5EA"
plt.rcParams.update({"font.family":font,"font.size":11,"axes.unicode_minus":False,
                     "text.color":ink,"xtick.color":gray,"ytick.color":gray})
fig=plt.figure(figsize=(12.3,6.8),facecolor="white")
put=fig.text
def rule(y):
    fig.add_artist(Line2D([.047,.951],[y,y],color=muted,lw=1.1))

put(.046,.911,"同一批请求里混入其他任务后，应该调用哪些历史？",fontsize=19.5,weight="bold")
put(.047,.855,"BANKING77 训练流  /  每个条件 8 个任务顺序  /  正确要求当前和下一版队列均分对",fontsize=11.6,color=gray)
rule(.817)
labels=["重访条件","冻结","门控共享","原单区","逐条选择","集合联合","联合减逐条，百分点"]
xs=[.047,.243,.345,.443,.542,.64,.729]
for j,(x,term) in enumerate(zip(xs,labels)):
    put(x,.757,term,ha="left" if j in (0,6) else "center",weight="bold",fontsize=11.5)
for y,(key,g,term) in zip([.696,.639,.582,.525,.468],
        [("pure","repeat","单任务"),("pair","repeat","两组混合"),("three","repeat","三组混合"),
         ("pair","other","两组中混入的请求"),("three","other","三组中混入的请求")]):
    if g=="other":
        fig.add_artist(Rectangle((.043,y-.013),.912,.055,transform=fig.transFigure,fc="#F1F5F7",ec="none",zorder=-1))
    q=s[key]["summary"][g]
    put(xs[0],y,term)
    for j,a in enumerate(("frozen","shared","old_local","mixture","union"),1):
        n=q["correct"][a]/q["n"]*100
        put(xs[j],y,f"{n:.2f}%",ha="center",color=teal if j==5 else ink,weight="bold" if j==5 else "normal")
    x,lo,hi=q["diff"]["union-mixture"]
    put(xs[6],y,f"{100*x:+.2f}   [{100*lo:+.2f},  {100*hi:+.2f}]",color=teal if lo>0 else orange if hi<0 else gray)
rule(.424)
put(.047,.365,"每批开头与后续的交付差异",fontsize=13,weight="bold")
put(.39,.365,"纵轴为集合联合相对逐条选择的正确率变化，单位为百分点",fontsize=10.7,color=gray)
deltas={w:[(c["new"]-c["prior"])*100/c["n"] for c in [h["times"][j] for j in range(4)]] for w,h in history.items()}
low=min(0.,min(min(v) for v in deltas.values()))
high=max(0.,max(max(v) for v in deltas.values()))
for j,(w,title) in enumerate(zip(deltas,["单任务","两组混合","三组混合"])):
    ax=fig.add_axes([.073+.315*j,.14,.24,.156])
    ax.set_title(title,loc="left",fontsize=11.2)
    ax.axhline(0,color="#738594",lw=.85)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=4)
    v=deltas[w]
    gap=max(1.,high-low)*.29
    ax.set_ylim(low-gap,high+gap)
    ax.set_xlim(-.6,3.6)
    ax.set_yticks([])
    ax.set_xticks(range(4),["1–8","9–32","33–128","129 以后"],fontsize=10)
    ax.bar(range(4),v,color=[teal if a>=0 else orange for a in v],width=.56)
    for i,h in enumerate(v):
        ax.text(i,h+(.09*gap if h>=0 else -.09*gap),f"{h:+.1f}",color=teal if h>=0 else orange,
                ha="center",va="bottom" if h>=0 else "top",fontsize=10.2)
put(.047,.043,"表中方括号为按意图成块重抽的 95% 区间。图中横轴为本批内到达的位置。重复顺序共用原始用户请求，不能当作独立样本。",fontsize=9.6,color=gray)
fig.savefig(HERE/"readout.png",dpi=148)
