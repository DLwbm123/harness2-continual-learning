"""Plot preregistered paired effects and post-hoc concentration by dialogue."""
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
fig=plt.figure(figsize=(13.8,7.0))
def label(x,y,s,sz=11,col=ink,b=False,align="left"):
    fig.text(x,y,s,fontsize=sz,color=col,fontweight="bold" if b else "normal",ha=align,va="center")
def line(x,y,u,v):
    fig.add_artist(Line2D([x,u],[y,v],transform=fig.transFigure,color=hair,lw=1))
def box(x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=col,ec="none",zorder=-1))
fresh=d["combined"]["shared"]["fresh"]
info=fresh["gt_minus"]["base"]
label(.035,.932,"撤去历史经验后，GT 筛选与等量随机的平均表现接近",19,ink,True)
label(.035,.864,"8 个未参与本轮学习的操作，共 89 段新对话。先合并同一对话的任务顺序，再按操作等权。",11.4,grey)
for i,(k,name) in enumerate([("base","普通学习"),("draw","等量随机"),("rp","R/P 与仲裁"),("gt","GT 跨任务筛选")]):
    x=.035+i*.235
    box(x,.722,.224,.089,"#E9F6F2" if i==3 else "#EFF4F7")
    label(x+.012,.766,name,11.2)
    label(x+.212,.766,f'{fresh["score"][k]:.2f}%',15,teal if i==3 else ink,True,"right")
line(.535,.174,.535,.665)
label(.035,.65,"GT 组减去各对照的正确率差值",13.5,ink,True)
label(.035,.588,"按操作配对重抽的 95% 区间，单位为百分点",10.8,grey)
for x,col,name in [(.354,blue,"主组"),(.436,teal,"复核组")]:
    box(x,.581,.009,.016,col)
    label(x+.015,.589,name,10.5,col)
ax=fig.add_axes([.135,.246,.30,.283])
ax.set(xlim=(-.98,2.6),ylim=(-.5,2.5),yticks=[],xticks=[-.5,0,.5,1,1.5,2,2.5])
ax.axvline(0,color="#7993A3",ls="--",lw=1.1)
for y in [.5,1.5]:
    ax.axhline(y,color=hair,lw=.65)
for i,(k,name) in enumerate([("base","普通学习"),("draw","等量随机"),("rp","R/P 与仲裁")]):
    ax.text(-.08,2-i,name,transform=ax.get_yaxis_transform(),va="center",ha="right",fontsize=11.4)
    for j,(g,col) in enumerate(zip(d["groups"],(blue,teal))):
        x=g["pools"]["fresh"]["gt_minus"][k]
        y=2-i+(.157 if not j else -.157)
        ax.plot(x['ci'],[y,y],lw=2.5,color=col,solid_capstyle="round")
        ax.scatter(x["mean"],y,s=65,color=col,edgecolors="white",zorder=3)
        ax.text(1.16,y,f'{x["mean"]:+.3f}',color=col,fontsize=10.6,ha="right",va="center",
                transform=ax.get_yaxis_transform())
ax.tick_params(length=0,labelsize=9.5,pad=6)
for s in ax.spines.values():
    s.set_visible(False)
label(.565,.65,"6 段对话改变了整段结果",13.5,ink,True)
label(.565,.588,"每段对 GT 相对普通学习总增量的贡献，单位为百分点",10.8,grey)
bx=fig.add_axes([.689,.246,.232,.283])
bx.set(ylim=(-.6,5.6),xlim=(-.11,.39),yticks=[],xticks=[-.1,0,.1,.2,.3])
bx.axvline(0,color="#7993A3",lw=1)
names=("租车查询","牙医预约","酒店预订","服务商查询","医生预约","往返航班预订","电影查询","美发预约")
for i,item in enumerate(fresh["affected"]):
    y=5-i
    dx=item["points"]
    col=teal if dx>0 else clay
    bx.barh(y,dx,height=.48,color=col)
    bx.text(-.08,y,names[item["operation"]],ha="right",va="center",transform=bx.get_yaxis_transform(),fontsize=10.7)
    bx.text(1.19,y,f"{dx:+.3f}",color=col,ha="right",va="center",transform=bx.get_yaxis_transform(),fontsize=10.7)
bx.tick_params(length=0,pad=6,labelsize=9.5)
for s in bx.spines.values():
    s.set_visible(False)
line(.035,.164,.965,.164)
label(.035,.111,f'两组合并后，GT 比普通学习高 {info["mean"]:.3f} 点，比等量随机高 {fresh["gt_minus"]["draw"]["mean"]:.3f} 点。两组共享验收题，不能视为独立重复。',11.2,ink,True)
label(.035,.052,"右图仅用于事后解释。每个分支都只用中性提示和最终线性读出作答，全部 89 段均纳入主结果。",10.5,grey)
fig.savefig(HERE/"effects.png",dpi=135,facecolor="white")
