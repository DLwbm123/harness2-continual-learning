"""Show cohort-specific paired estimates without treating permutations as samples."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'recorded'/'summary.json').read_text())
families={v.name for v in font_manager.fontManager.ttflist}
face=next((v for v in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei")
           if v in families),"sans-serif")
ink,gray,grid="#162F48","#50657A","#DDE5EC"
teal,blue="#00796D","#355AA5"
plt.rcParams.update({"font.family":[face,"DejaVu Sans"],"axes.unicode_minus":False,"text.color":ink,
                     "xtick.color":gray,"ytick.color":ink})
fig=plt.figure(figsize=(12,5.75),facecolor="white")


def label(x,y,s,sz=11,c=ink,b=False,ha='left'):
    fig.text(x,y,s,fontsize=sz,color=c,fontweight="bold" if b else "normal",ha=ha,va='center')


def rule(y):
    fig.add_artist(Line2D([.04,.96],[y,y],transform=fig.transFigure,color=grid,lw=1))


label(.04,.915,'撤掉经验后，延迟筛选只在部分比较中有收益',19,ink,True)
label(.04,.836,'D 分支减去各对照的整段正确率，单位为百分点。正值表示 D 更高，横线为按操作配对重抽的 95% 区间。',11,gray)
rule(.78)
label(.04,.71,'D 的对照',12,ink,True)
for j,(title,name,lo,hi,ticks) in enumerate([
    ('新任务 · 432 段','transfer',-.93,1.04,[-.8,-.4,0,.4]),
    ('旧任务终点 · 448 段','endpoint',-1.8,3.1,[-1,0,1,2])]):
    left=.258+.371*j
    label(left,.71,title,12.6,ink,True)
    ax=fig.add_axes([left,.218,.323,.425])
    ax.set_xlim(lo,hi)
    ax.set_ylim(-.54,2.54)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.tick_params(axis='x',length=0,pad=6,labelsize=10)
    for edge in ax.spines.values():
        edge.set_visible(False)
    for x in ticks:
        ax.axvline(x,color=gray if x==0 else grid,lw=1 if x==0 else .7,zorder=0)
    for i,(diff,caption) in enumerate([('D-A','A   普通 LoRA'),('D-B','B   经验教学'),('D-C','C   最大奇异值')]):
        if j==0:
            label(.04,.218+.425*(2-i+.54)/3.08,caption,11.5,ink,True)
        for c,col in enumerate((teal,blue)):
            y=2-i+.144*(1-2*c)
            obj=data['cohorts'][c][name]['comparisons'][diff]
            lower,upper=obj['ci']
            ax.plot([lower,upper],[y,y],color=col,lw=2)
            ax.scatter([obj['mean']],[y],s=49,color=col,ec="white",lw=.95,zorder=3)
            ax.text(hi-.02*(hi-lo),y,f"{obj['mean']:+.2f}",color=col,ha='right',va='center',fontsize=10)
rule(.121)
label(.04,.063,'●  主组',10.5,teal,True)
label(.142,.063,'●  复核组',10.5,blue,True)
label(.273,.063,'每组学习 8 项操作，各取 64 条顺序。两组共用同一批新任务，旧任务留出对话各 224 段。',10.3,gray)
fig.savefig(HERE/'effects.png',dpi=145,metadata={'Software':'Matplotlib'})
