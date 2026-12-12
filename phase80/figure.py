"""Distinguish the value of historical revisions from replacing this request's answer."""
from diagnose import changes
from setup80 import HERE
from matplotlib import use
use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D


def draw():
    data=changes()
    names={f.name for f in font_manager.fontManager.ttflist}
    font=next(f for f in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Source Han Sans SC") if f in names)
    ink="#143048"
    grey="#536A77"
    teal="#047365"
    blue="#385B92"
    pale="#DFE7EA"
    plt.rcParams.update({"font.family":font,"text.color":ink,"font.size":11,
                         "axes.unicode_minus":False,"xtick.color":grey,"ytick.color":grey,
                         "axes.labelcolor":grey,"axes.axisbelow":True})
    fig=plt.figure(figsize=(12.8,6.2),facecolor="white")
    fig.text(.04,.909,"查到的新信息，应该立即替换当前答案吗？",fontsize=20.5,weight="bold")
    fig.text(.041,.849,"真实长短输入配对  ·  同一模型、各四条训练流。两图横轴都是批次，纵轴是每 100 条当批请求多答对的次数。",fontsize=11.4,color=grey)
    fig.add_artist(Line2D([.04,.955],[.802,.802],color=pale))
    fig.text(.041,.731,"逐条修改旧目标，相对一直保留初始目标",fontsize=13.5,weight="bold")
    fig.text(.523,.731,"查完就用长答案，相对保留同一条的短答案",fontsize=13.5,weight="bold")
    for idx in range(2):
        ax=fig.add_axes([.078+idx*.48,.259,.342,.39])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="y",color=pale,lw=.7)
        ax.axhline(0,color=grey,lw=1.)
        ax.set(xticks=range(2,8),xlim=(1.85,7.25),ylim=(-2.15,6.35),yticks=[-2,0,2,4,6])
        ax.set_xticklabels([f"第 {n} 批" for n in range(2,8)])
        for w,col,marker in (("bank",blue,"o"),("moving",teal,"s")):
            def delta(r):
                net=r["corrected"]-r["harmed"] if idx else r["delivered"]-r["keep"]
                return net*100/r["n"]
            y=[delta(r) for r in data[w][1:]]
            ax.plot(range(2,8),y,color=col,lw=2.3,marker=marker,mfc="white",mew=1.75,ms=6)
            ax.text(7.26,y[-1],f"{y[-1]:+.2f}",va="center",color=col,weight="bold")
    for x,col,m,title in ((.055,blue,"o","BANKING77"),(.2,teal,"s","CLINC150 动态分派")):
        fig.add_artist(Line2D([x,x+.019],[.148,.148],c=col,marker=m,mfc="white",lw=1.85,ms=5,mew=1.3))
        fig.text(x+.027,.148,title,va="center",color=col)
    fig.text(.523,.143,"追加查阅的当批净贡献合计为  +828 次  和  -542 次",fontsize=11.4,weight="bold")
    fig.text(.041,.054,"首批全量读目录用于初始化。其后每批追加约 20%。左图两种方法各自选择查阅名单，右图仅改变当次交付，不撤销后续学习。",color=grey,fontsize=10.2)
    fig.savefig(HERE/"benefit.png",dpi=150)


if __name__=="__main__":
    draw()
