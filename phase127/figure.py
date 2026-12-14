"""Compare the four supervision settings and their paired information effects."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent


def draw(groups):
    families = {a.name for a in font_manager.fontManager.ttflist}
    family = next((v for v in ("PingFang SC","Hiragino Sans GB","Source Han Sans SC",
                               "Noto Sans CJK SC","Microsoft YaHei") if v in families),"sans-serif")
    ink, gray, hair = "#132D43","#4B6577","#DCE5EA"
    colors, shapes = ("#006B66","#784399"), ("o","D")
    plt.rcParams.update({"font.family":[family,"DejaVu Sans"],"text.color":ink,
                         "axes.unicode_minus":False,"xtick.color":gray,"ytick.color":ink})
    fig=plt.figure(figsize=(13.4,6.4))
    def line(x1,y1,x2,y2):
        fig.add_artist(Line2D([x1,x2],[y1,y2],color=hair,lw=.9,transform=fig.transFigure))
    def put(x,y,s,size=11,tone=ink,weight="normal",align="left"):
        fig.text(x,y,s,fontsize=size,color=tone,fontweight=weight,ha=align,va="center")
    put(.038,.91,"标准答案用在哪里，对最终表现影响最大？",18,weight="bold")
    put(.038,.837,"同一条任务流、同一套 R + P 筛选，每次写入 6 条。只改变训练阶段能看到的标注。",11,gray)
    for i,label in enumerate(("主组","复核组")):
        x=.778+.093*i
        fig.add_artist(Line2D([x],[.907],marker=shapes[i],markersize=7,linestyle="none",
                               color=colors[i],transform=fig.transFigure))
        put(x+.012,.907,label,11,colors[i])
    for y in (.783,.152):
        line(.038,y,.965,y)
    line(.442,.202,.442,.722)
    put(.038,.716,"八项任务的最终正确率",13,weight="bold")
    put(.482,.716,"增加训练标注后的配对差值（百分点）",13,weight="bold")
    put(.046,.612,"训练时使用 GT 的环节",10.7,gray)
    for j,label in enumerate(("主组","复核组")):
        put(.296+j*.094,.612,label,11,colors[j],align="center")
    for i,(m,label) in enumerate(zip("NSFG",("不使用","只用于筛选","只用于参数拟合","筛选与拟合都使用"))):
        y=.53-.093*i
        if i==3:
            fig.add_artist(Rectangle((.036,y-.046),.396,.092,transform=fig.transFigure,
                                      fc="#EDF4F6",ec="none",zorder=-1))
        line(.036,y+.046,.432,y+.046)
        put(.046,y,m,11,gray,weight="bold")
        put(.077,y,label,11.1)
        for j,g in enumerate(groups):
            v=g["final"]["values"][m]["joint"][0]
            put(.296+j*.094,y,f"{v:.2f}%",12,colors[j],weight="bold" if i==3 else "normal",align="center")
    data=[("GN","两处同时加 GT"),("SN","只给筛选加 GT"),("FN","只给拟合加 GT"),
          ("GF","拟合已有 GT，再给筛选"),("GS","筛选已有 GT，再给拟合")]
    ax=fig.add_axes([.654,.257,.22,.388])
    vals=[[g["final"]["effects"]["joint"][m]["ci"] for g in groups] for m,_ in data]
    lo=min([0]+[d[1] for row in vals for d in row])
    hi=max([0]+[d[2] for row in vals for d in row])
    pad=max(.1,(hi-lo)*.05)
    ax.set(xlim=(lo-pad,hi+pad),ylim=(-.45,len(data)-.55))
    ax.set_yticks(range(len(data)-1,-1,-1), [x for _,x in data],fontsize=10.7)
    ax.tick_params(axis="both",length=0,pad=7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.spines[:].set_visible(False)
    ax.grid(axis="x",color=hair,lw=.75)
    ax.axvline(0,color=gray,lw=1.)
    for i,row in enumerate(vals):
        for j,(v,left,right) in enumerate(row):
            y=len(vals)-1-i+(.15 if j==0 else -.15)
            ax.plot([left,right],[y,y],color=colors[j],lw=2,solid_capstyle="round")
            ax.scatter([v],[y],color=colors[j],s=48,marker=shapes[j],edgecolor="white",lw=.75,zorder=5)
            ax.text(hi+3.0*pad,y,f"{v:+.2f}",color=colors[j],va="center",fontsize=10.6)
    put(.038,.091,"每组 256 段评分对话以 64 种顺序重复评估。横线为按任务配对重抽的 95% 区间。测试标注只用于最终评分。",10.4,gray)
    fig.savefig(HERE/"effects.png",facecolor="white",dpi=130)
    plt.close(fig)


if __name__=="__main__":
    draw(json.loads((HERE/"recorded"/"summary.json").read_text())["groups"][:2])
