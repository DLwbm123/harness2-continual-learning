"""Plot trajectories of the same proposed edit and the matched control comparisons."""
from setup74 import HERE,stage,SEEDS,sequence
from streams import plans
from matplotlib import use
use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
import json


def trajectories(d):
    ref=[json.loads(row) for row in (stage(58)/"recorded"/"decisions.jsonl").read_text().splitlines()][:9048]
    pos=sum(sequence(740),[])
    stages=d["cost"]["updates"][SEEDS.index(740)]
    tables=plans(740)
    for j,name,src,dst in ((373,1470,54,33),(419,2648,8,15),(2122,157,8,5)):
        row=ref[pos[j]]
        assert row["index"]==name
        points=[(t+1,a,b,w) for t,step in enumerate(stages) for i,a,b,w in step["changes"] if i==j]
        assert all((a,b)==(src,dst) for t,a,b,w in points)
        origin=next(k for k,b in enumerate(sequence(740)) if pos[j] in b)
        assert tables[origin][src]==tables[origin][dst]==tables[origin][row["target"]]
        print(name,origin+1,tables[origin][src],src,dst,row["target"],[(p,round(w,3)) for p,a,b,w in points])
        yield name,points


def plot():
    report=json.loads((HERE/"recorded"/"summary.json").read_text())
    names={f.name for f in font_manager.fontManager.ttflist}
    font=next(f for f in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Source Han Sans SC") if f in names)
    ink="#132D42"
    grey="#4E6776"
    green="#0B7566"
    blue="#42679B"
    red="#B24B26"
    plt.rcParams.update({"font.family":font,"axes.labelcolor":grey,"text.color":ink,"font.size":10.5,
                         "axes.unicode_minus":False,"xtick.color":grey,"ytick.color":grey,"axes.axisbelow":True})
    fig=plt.figure(figsize=(13,6.45))
    fig.text(.046,.91,"哪些旧判断值得改？",fontsize=21,weight="bold")
    fig.text(.047,.846,"BANKING77 训练流  ·  9,048 条请求，12 种重排。受限分支每条流只读取 2,840 条长目录表示。",fontsize=11.9,color=grey)
    fig.add_artist(Line2D([.046,.95],[.803,.803],color="#DAE4E9"))
    fig.text(.047,.739,"同一修改提案，后续批次给它多少权重",fontsize=13.3,weight="bold")
    fig.text(.52,.739,"逐项分配相对各对照的两版全对率差",fontsize=13.3,weight="bold")
    a=fig.add_axes([.087,.318,.358,.356])
    b=fig.add_axes([.649,.295,.244,.391])
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    a.grid(axis="y",lw=.65,c="#DAE4E9")
    a.set_xlim(1.75,7.25)
    a.set_xticks(range(2,8))
    a.set_ylim(-.05,1.06)
    a.set_yticks([0,.25,.5,.75,1])
    a.set_yticklabels(["0","25%","50%","75%","100%"])
    a.set_xlabel("已收到回执的批次数",labelpad=7)
    for (name,points),color,style in zip(trajectories(report),[green,blue,red],["o","s","^"],strict=True):
        a.plot([t for t,x,y,w in points],[w for t,x,y,w in points],marker=style,
               color=color,label=str(name),lw=2.1,ms=6,mfc="white",mew=1.7)
    legends=[("1470  正确修改逐渐被采纳",green,"o"),("2648  正确修改又被撤回",blue,"s"),("157    两项都错也被采纳",red,"^")]
    for i,(text,color,marker) in enumerate(legends):
        y=.181-i*.043
        fig.add_artist(Line2D([.072,.09],[y,y],c=color,marker=marker,mfc="white",lw=1.4,ms=4.7,mew=1.3))
        fig.text(.105,y,text,color=color,va="center",fontsize=10.5)
    b.grid(axis="x",lw=.65,c="#DAE4E9")
    b.axvline(0,c=grey,lw=1.)
    b.axvline(-1,c=red,ls="--",lw=1.)
    b.set_xlim(-1.22,4.05)
    b.set_ylim(-.6,5.65)
    b.set_xticks([-1,0,1,2,3,4])
    b.set_yticks([])
    b.set_xlabel("百分点",labelpad=6)
    pairs=[("all","全量长目录"),("original","不改"),("rewrite","全部改"),("scalar","同名单共用步长"),
           ("shuffle","同名单打乱权重"),("separate","同名单独立估计")]
    for i,(k,label) in enumerate(pairs):
        y=5-i
        v,lo,hi=report["summary"]["joint"]["diff"]["joint-"+k]
        color=green if lo>0 else blue
        b.errorbar([100*v],[y],xerr=[[100*(v-lo)],[100*(hi-v)]],color=color,lw=2.1,fmt="o",capsize=3.5,ms=5.3)
        b.text(-1.48,y,label,va="center",ha="right",fontsize=10.4)
        b.text(4.25,y,f"{v*100:+.2f}" if abs(v)>.00005 else f"{v*100:+.3f}",va="center",color=color,fontsize=10.7)
    fig.text(.517,.157,"横线为按意图配对重抽的 95% 区间。虚线表示预设的非劣界。",color=grey,fontsize=10.2)
    fig.text(.517,.105,"逐条独立估计与原联合方案仅相差 2 项。",color=blue,fontsize=10.6)
    fig.text(.047,.032,"第 74 阶段使用缓存重放。左图是事后选取的第 740 号顺序中的三个实例，行号来自原始训练分区，没有提案的时点不画点。",fontsize=9.5,color=grey)
    fig.savefig(HERE/"credit.png",dpi=140)


if __name__=="__main__":
    plot()
