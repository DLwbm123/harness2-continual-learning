"""The timeline and the two populations behind the mixed result."""
from diagnose import inspect
from spec76 import HERE
from matplotlib import use
use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D


def draw():
    data=inspect()
    names={f.name for f in font_manager.fontManager.ttflist}
    font=next(f for f in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Source Han SC") if f in names)
    ink="#112D40"
    label="#526877"
    teal="#007666"
    blue="#37659C"
    rust="#B24F2D"
    pale="#DAE4E9"
    plt.rcParams.update({"font.family":font,"text.color":ink,"font.size":10.6,
                         "axes.unicode_minus":False,"xtick.color":label,"ytick.color":label,
                         "axes.labelcolor":label,"axes.axisbelow":True})
    canvas=plt.figure(figsize=(12.6,6.22),facecolor="white")
    canvas.text(.042,.91,"旧参数什么时候可以接管？",fontsize=20.5,weight="bold")
    canvas.text(.043,.85,"BANKING77 训练流  ·  7 个任务各出现 3 次。重访时使用同类的新问题，按当前和下一版都分派正确计分。",fontsize=11.3,color=label)
    canvas.add_artist(Line2D([.043,.957],[.802,.802],color=pale))
    canvas.text(.044,.738,"分任务到达，同类新问题随重访改善",fontsize=13.2,weight="bold")
    canvas.text(.54,.738,"混合到达时，另一组请求的损失抵消了主任务收益",fontsize=13.2,weight="bold")
    a=canvas.add_axes([.085,.267,.343,.377])
    b=canvas.add_axes([.587,.267,.338,.377])
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="y",color=pale,lw=.7)
    a.set(ylim=(60,101),xticks=[1,2,3],xlim=(.87,3.35),yticks=range(60,101,10))
    a.set_yticklabels([str(v)+"%" for v in range(60,101,10)])
    a.set_xticklabels(["首次到达","第一次重访","第二次重访"])
    a.text(.94,70.57+3.4,"70.6%",fontsize=11,ha="left")
    left=data["clean"]
    for name,color,m in (("scope",teal,"o"),("anchor",blue,"s"),("frozen",label,"^")):
        heights=[100*left[f"visit{j}"][name]/left[f"visit{j}"]["n"] for j in range(1,4)]
        a.plot([1,2,3],heights,c=color,lw=2.25,marker=m,mfc="white",mew=1.7,ms=6)
        a.text(3.09,heights[-1],f"{heights[-1]:.1f}%",color=color,va="center",weight="bold")
    for x,c,m,name in ((.073,teal,"o","允许重判"),(.201,blue,"s","只用初始目标"),(.353,label,"^","冻结模型")):
        canvas.add_artist(Line2D([x,x+.018],[.159,.159],c=c,marker=m,mfc="white",ms=5,lw=1.7,mew=1.3))
        canvas.text(x+.026,.159,name,c=c,va="center",fontsize=10.3)
    b.set(ylim=(0,100),yticks=range(0,101,25),xlim=(-.56,1.56),xticks=[0,1])
    b.set_yticklabels([str(x)+"%" for x in range(0,101,25)])
    b.set_xticklabels(["主任务请求","混入的其他任务请求"])
    right=data["mixed"]
    for j,g in enumerate(("majority","minority")):
        row=right[g]
        levels=[row[k]*100/row["n"] for k in ("frozen","scope")]
        for i,y in enumerate(levels):
            c=label if not i else (teal if j==0 else rust)
            x=j+(i-.5)*.35
            b.bar(x,y,.28,color=c,zorder=2)
            b.text(x,y+2.6,f"{y:.1f}%",ha="center",color=c)
        canvas.text(.675+j*.16,.162,f"净变化  {row['fixed']-row['hurt']:+,} 次",ha="center",
                    color=teal if not j else rust,fontsize=10.3)
    canvas.text(.043,.054,"每种条件 16 次重排，共用 9,048 条问题。右图只看重访，每组左栏为冻结模型，右栏为允许重判的局部方法。",color=label,fontsize=10.3)
    canvas.savefig(HERE/"transfer.png",dpi=155)


if __name__=="__main__":
    draw()
