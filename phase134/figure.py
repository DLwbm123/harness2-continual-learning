"""Quick view of paired changes and the reliability of disputed training signals."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/"recorded"/"summary.json").read_text())
candidates=json.loads((HERE/"recorded"/"candidates.json").read_text())
families={v.name for v in font_manager.fontManager.ttflist}
face=next((v for v in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei")
           if v in families),"sans-serif")
ink,grey,hair="#112E42","#486372","#DDE5E8"
teal,clay="#00756B","#AF4E1C"
plt.rcParams.update({"font.family":[face,"DejaVu Sans"],"axes.unicode_minus":False,"text.color":ink,
                     "xtick.color":grey,"ytick.color":ink})
fig=plt.figure(figsize=(13.3,7.45))
def text(x,y,s,size=11,col=ink,bold=False,ha="left"):
    fig.text(x,y,s,fontsize=size,color=col,fontweight="bold" if bold else "normal",ha=ha,va="center")
def line(x,y,u,v):
    fig.add_artist(Line2D([x,u],[y,v],transform=fig.transFigure,color=hair,lw=1))

text(.038,.936,"撤掉旧经验后，无 GT 的两种写入方式都未稳定提分",19,bold=True)
text(.038,.871,"学完 8 项操作，使用相同的中性提示和训练后的线性读出，在 5 项操作的 370 段新对话上评分。",11.6,grey)
line(.036,.819,.965,.819)
line(.633,.195,.633,.769)
line(.036,.156,.965,.156)
text(.038,.752,"相对同监督普通学习的整段正确率变化",13.5,bold=True)
text(.038,.697,"单位为百分点，横线为按任务重抽的 95% 区间",10.5,grey)
for j,(name,color,marker) in enumerate([("主组",teal,"o"),("复核组",clay,"D")]):
    x=.433+.093*j
    fig.add_artist(Line2D([x],[.697],ls="none",marker=marker,ms=6.5,color=color,transform=fig.transFigure))
    text(x+.011,.697,name,10.5,color)
ax=fig.add_axes([.213,.252,.295,.392])
ax.set(xlim=(-1.92,4.39),ylim=(-.58,5.58))
ax.spines[:].set_visible(False)
ax.set_xticks([-1,0,1,2,3,4],["−1","0","+1","+2","+3","+4"])
ax.set_yticks([])
ax.tick_params(axis="x",length=0,pad=8)
ax.grid(axis="x",color=hair,lw=.8)
ax.axvline(0,color=grey,lw=1.1)
def top(y):
    return .252+.392*(y+.58)/6.16
for i,(m,label) in enumerate([("N","无 GT"),("S","历史有 GT"),("G","拟合也有 GT")]):
    y=5-2*i
    text(.038,top(y-.5),label,10.8,bold=True)
    if i:
        line(.037,top(y+.5),.607,top(y+.5))
    for k,(arm,desc) in enumerate((("pairs","纠错样本"),("step","直接更新"))):
        text(.201,top(y-k),desc,10.3,grey,ha="right")
        for c,color,marker in ((0,teal,"o"),(1,clay,"D")):
            a=data[str(c)][m]["fresh"][arm]["base"]
            v=a["mean"]
            yp=y-k+.184-.368*c
            ax.plot(a["ci"],[yp,yp],color=color,lw=1.9,solid_capstyle="round")
            ax.scatter(v,yp,marker=marker,c=color,s=39,edgecolor="white",lw=.7,zorder=5)
            text(.602,top(yp),f"{v:+.3f}".replace("-","−"),10.1,color,ha="right")
text(.661,.752,"经验与模型有分歧时，谁对了？",13.5,bold=True)
text(.661,.697,"无 GT 训练结束后，用真值核对经验目标",10.5,grey)
for i,(label,num,den) in enumerate((("全部写入位置","valid","used"),("与模型冲突的位置","valid_conflict","conflict"),
                                   ("冲突位置去重后","distinct_valid_conflict","distinct_conflict"))):
    y=.611-.133*i
    n,k=[sum(candidates["N"+c][0][p] for c in "01") for p in (num,den)]
    color=teal if i==0 else clay
    text(.661,y,label,11.2)
    text(.961,y,f"{n} / {k}    {n/k:.1%}",11.1,color,True,"right")
    for width,fc in ((1.,"#E5ECEF"),(n/k,color)):
        fig.add_artist(Rectangle((.661,y-.054),.300*width,.022,transform=fig.transFigure,fc=fc,ec="none"))
text(.661,.226,"同一历史字段会出现在多种任务顺序中。",10.3,grey)
text(.038,.102,"左图每组 185 段，先合并 64 种顺序再按任务等权平均。历史有 GT 时仅给历史候选与探测提供真值，拟合也有 GT 时普通学习同样混入 50% 真值。",10.2,grey)
text(.038,.054,"右图仅核对训练位置。有效纠正要求目标与首次给值事件相符，且不晚于该事件。对照两组使用相同的操作类型，不能视为独立领域。",10.2,grey)
fig.savefig(HERE/"effects.png",dpi=125,facecolor="white")
plt.close(fig)
