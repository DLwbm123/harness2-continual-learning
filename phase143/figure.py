"""Plot task-macro effects and the largest paired dialogue contributions."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
d=json.loads((HERE/"recorded"/"summary.json").read_text())
families={v.name for v in font_manager.fontManager.ttflist}
face=next((v for v in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei")
           if v in families),"sans-serif")
ink,grey,hair="#132F43","#496475","#D6E1E6"
teal,clay,blue="#007868","#B45124","#295B92"
plt.rcParams.update({"font.family":[face,"DejaVu Sans"],"axes.unicode_minus":False,"text.color":ink,
                     "xtick.color":grey,"ytick.color":ink})
fig=plt.figure(figsize=(13.8,6.7))
def label(x,y,s,sz=11,col=ink,b=False,align="left"):
    fig.text(x,y,s,fontsize=sz,color=col,fontweight="bold" if b else "normal",ha=align,va="center")
def line(x,y,u,v):
    fig.add_artist(Line2D([x,u],[y,v],transform=fig.transFigure,color=hair,lw=1))
def box(x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=col,ec="none",zorder=-1))
summary=d["combined"]["pools"]
label(.038,.92,"撤掉旧经验后，跨场景规则的收益没有在三批对话上复现",20,ink,True)
label(.039,.855,"整段正确率相对普通学习的变化（百分点）   /   每段对话先合并任务顺序，再对操作等权",12,grey)
line(.038,.808,.962,.808)
label(.038,.75,"三批跨操作对话",14,ink,True)
policies=[("pair","原纠错",grey),("rule","无 GT 规则",teal),("gt_rule","GT 重选规则",blue)]
for (key,name,col),x in zip(policies,[.245,.335,.44]):
    box(x,.744,.009,.013,col)
    label(x+.014,.75,name,10,col)
ax=fig.add_axes([.157,.185,.37,.49])
ax.set_xlim(-2.65,1.03)
ax.set_ylim(-.58,2.59)
ax.set_yticks([])
ax.set_xticks([-2.5,-2,-1.5,-1,-.5,0,.5,1])
ax.tick_params(axis="x",labelsize=10,length=0,pad=8)
for v in ax.spines.values():
    v.set_visible(False)
for x in (-2.5,-2,-1.5,-1,-.5,0,.5,1):
    ax.axvline(x,color=grey if x==0 else "#E1E9EB",lw=1.15 if x==0 else .65,zorder=0)
for i,(k,name) in enumerate([("fresh","上轮 89 段"),("new","新题 34 段"),("prior","旧题 184 段")]):
    y=2-i
    label(.042,.185+.49*(y+.58)/3.17,name,12)
    for j,(arm,_,col) in enumerate(policies):
        z=y+.236*(1-j)
        val=summary[k]["effects"][arm+"-base"]["mean"]
        ax.barh(z,val,height=.151,color=col,zorder=2)
        ax.text(val+(.055 if val>0 else -.055),z,f"{val:+.2f}",color=col,
                ha="left" if val>0 else "right",va="center",fontsize=10.5)
line(.55,.75,.55,.145)
label(.584,.75,"无 GT 规则改变了哪些对话？",14,ink,True)
upper=summary["fresh"]["effects"]["rule-base"]["affected"][0]
lower=summary["new"]["effects"]["rule-base"]["affected"][0]
for top,col,bg,text,detail,note in (
        (.688,teal,"#EAF6F2","电影查询",f"复核组 64 条顺序中有 {upper['up']} 条修正了类型判断。",
         f"剔除这一段后，89 段上的增益降至 {upper['without_dialogue']:+.3f} 点。"),
        (.414,clay,"#FBF0E9","长途车购票",f"主组 64 条顺序中有 {lower['down']} 条把日期当成具体时刻。",
         "这一项只有一段对话，贡献了新题的全部降幅。")):
    box(.582,top-.233,.38,.232,bg)
    label(.601,top-.05,text,13,col,True)
    effect=upper if col==teal else lower
    label(.941,top-.05,f"{effect['points']:+.3f} 点",13,col,True,"right")
    label(.601,top-.116,detail,11)
    label(.601,top-.177,note,10.5,grey)
line(.038,.113,.962,.113)
label(.039,.065,"右侧为事后诊断，主结果保留全部对话。两组使用相同的验收题，128 条学习顺序不能算作 128 个独立测试集。",10.5,grey)
fig.savefig(HERE/"effects.png",dpi=144,facecolor="white")
