"""Render only the paired contrasts from 94–97. No model or corpus access."""
import json
import math
from pathlib import Path
from matplotlib import use
use("Agg")
from matplotlib import font_manager,pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ROWS=[("交付给当前用户","即时加延迟 减 最低分差",94,"served","both-low",True),
      ("交付给当前用户","即时加延迟 减 仅即时",94,"served","both-current",True),
      ("后四批只看短提示","即时加延迟 减 仅即时",94,"solo","both-current",False),
      ("后四批只看短提示","即时加延迟 减 延迟错配",94,"solo","both-shift",False),
      ("未采用的材料值得写入吗","全部写入 减 仅写采用项",94,"teach","complete-adopted",False),
      ("更会替另一个模型选材料吗","更新后 减 初始，比较下一批",96,"future","fresh-early",False)]


def read():
    data={}
    for i in (94,95,96,97):
        p=ROOT/f"phase{i}"/"recorded"/"summary.json"
        if p.is_file():
            data[i]=json.loads(p.read_text())["worlds"]
    assert 94 in data and 95 in data
    return data


def plot(data,dest,dpi=178):
    fonts={f.name for f in font_manager.fontManager.ttflist}
    family=next(f for f in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Source Han Sans SC") if f in fonts)
    ink="#173446"
    sub="#4D6978"
    colors=["#5864A4","#067865"]
    pale="#DDE6E7"
    plt.rcParams.update({"font.family":family,"axes.unicode_minus":False,
                         "text.color":ink,"font.size":11,"xtick.color":sub})
    worlds=("bank","moving")
    entries=[r for r in ROWS if r[2] in data]
    n=len(entries)
    def value(i,r,w):
        m=r[2]+i
        if m in data:
            return [100*x for x in data[m][w]["summary"][r[3]]["diff"][r[4]]]
        return None
    limits=[abs(x) for i in range(2) for w in worlds for r in entries for x in (value(i,r,w) or [])]
    maxabs=max(limits+[1.06])
    tick=next(v for v in (.25,.5,1,2,5,10,20,50) if maxabs<=3*v)
    bound=max(2,math.ceil(maxabs/tick))
    size=tick*(bound+.15)
    fig=plt.figure(figsize=(14.3,8.15),facecolor="white")
    fig.text(.04,.923,"同样的查阅预算，哪些变化能帮到后续请求？",fontsize=20,weight="bold")
    fig.text(.04,.868,"两版分派都正确的比例差，单位为百分点。即时指本批交付的收益，延迟指下一批的教学收益。",fontsize=11.8,color=sub)
    for i,name in enumerate(("缓存计算","实际推理路径")):
        left=.716+i*.126
        fig.add_artist(Line2D([left,left+.021],[.927,.927],lw=2,color=colors[i],transform=fig.transFigure))
        fig.add_artist(Line2D([left+.0105],[.927],ls="",marker="o" if i else "s",ms=6,color=colors[i],transform=fig.transFigure))
        fig.text(left+.028,.922,name,fontsize=10.8)
    fig.add_artist(Line2D([.04,.96],[.83,.83],color=pale))
    base,height=.207,.535
    for j,row in enumerate(entries):
        mid=base+height*(1-(j+.5)/n)
        fig.text(.04,mid+.006,row[0],fontsize=11.7,weight="bold")
        fig.text(.04,mid-.021,row[1],fontsize=10.4,color=sub)
    fig.text(.04,.776,"比较项",fontsize=13.2,weight="bold")
    for s,(w,title) in enumerate(zip(worlds,("BANKING77","动态 CLINC150"),strict=True)):
        x=.275+.356*s
        fig.text(x,.776,title,fontsize=13.2,weight="bold")
        fig.text(x+.313,.776,"差值",ha="right",fontsize=10.6,color=sub)
        ax=fig.add_axes([x,base,.247,height])
        ax.set_xlim(-size,size)
        ax.set_ylim(-.5,n-.5)
        ax.set_yticks([])
        marks=[tick*k for k in range(-bound,bound+1)]
        ax.set_xticks(marks,[f"{v:g}" for v in marks])
        ax.tick_params(axis="x",pad=6,length=0)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x",color=pale,lw=.7)
        ax.axvline(0,color="#718E99",lw=1)
        for j,row in enumerate(entries):
            y=n-1-j
            if j:
                ax.axhline(y+.5,color=pale,lw=.85)
            if row[5]:
                ax.plot([-1,-1],[y-.5,y+.5],ls="--",color="#98502E",lw=1.3)
            for i,offset in enumerate((.168,-.168)):
                z=value(i,row,w)
                yy=y+offset
                if z is not None:
                    point,l,h=z
                    ax.plot([l,h],[yy,yy],color=colors[i],lw=2,solid_capstyle="round")
                    ax.plot(point,yy,marker="o" if i else "s",ms=6.5,mec="white",mew=.55,color=colors[i])
                fig.text(x+.313,base+height*(yy+.5)/n-.006,
                         f"{z[0]:+.2f}" if z is not None else "—",
                         ha="right",fontsize=10.7,color=colors[i])
    fig.text(.04,.104,"实线表示按意图或原始领域配对重抽的 95% 区间。零线右侧表示前者更好。前两行虚线为预设的 -1 点非劣界。",fontsize=10.6,color=sub)
    fig.text(.04,.059,"两条路径复用训练语料。实际推理路径中，未采用材料的作用由同一批真实表示上的两份解析读出配对估计。",fontsize=10.6,color=sub)
    fig.savefig(dest,dpi=dpi,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot(read(),HERE/"interventions.png")
