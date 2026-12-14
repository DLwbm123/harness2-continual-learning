"""Show policy effects and individual credit on separate scales."""
from report import P
import json
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def draw():
    g = json.loads((P/"summary.json").read_text())["groups"][:2]
    families = {a.name for a in font_manager.fontManager.ttflist}
    family = next((v for v in ("PingFang SC","Hiragino Sans GB","Source Han Sans SC",
                               "Noto Sans CJK SC","Microsoft YaHei") if v in families),"sans-serif")
    ink, shade, line = "#16334B", "#52697B", "#D9E4EB"
    plt.rcParams.update({"font.family":[family,"DejaVu Sans"],"text.color":ink,
                         "axes.unicode_minus":False,"xtick.color":shade,"ytick.color":ink})
    colors, shapes = ("#00756F","#7653A7"), ("o","D")
    fig = plt.figure(figsize=(13,6.1))
    fig.text(.04,.91,"两个分数能挑出值得长期写入的经验吗？",size=18,weight="bold")
    fig.text(.04,.844,"左图比较完整策略的最终正确率，右图核验单条经验的估计。两图以百分点计，刻度不同。",size=11.4,color=shade)
    for i,label in enumerate(("主组","复核组")):
        x=.777+.09*i
        fig.add_artist(Line2D([x],[.924],marker=shapes[i],markersize=7,linestyle="none",
                              color=colors[i],transform=fig.transFigure))
        fig.text(x+.012,.912,label,size=11,color=colors[i])
    for y in (.80,.12):
        fig.add_artist(Line2D([.04,.967],[y,y],color=line,lw=.85))
    fig.text(.04,.735,"联合筛选减各对照",size=13.5,weight="bold")
    fig.text(.537,.735,"各分数前六条减随机期望",size=13.5,weight="bold")
    left = [[r["final"]["contrasts"][a]["ci"] for r in g]
            for a in ("retention","plasticity","persist","immediate","random")]
    right = [[r["attribution"][metric][arm]["lift"] for r in g] for metric,arm in [
        ("old","retention"),("gain","plasticity"),("pre","plasticity"),("post","plasticity")]]
    def panel(x,w,names,parts,digits):
        ax = fig.add_axes([x,.225,w,.452])
        vals = [v for row in parts for v in row]
        lo = min([0]+[v[1] for v in vals])
        hi = max([0]+[v[2] for v in vals])
        step = max(.001,hi-lo)
        ax.set_xlim(lo-.06*step,hi+.06*step)
        ax.set_ylim(-.46,len(parts)-.54)
        ax.set_yticks(list(range(len(parts)))[::-1],names)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both",length=0,labelsize=10.5,pad=7)
        ax.grid(axis="x",color=line,lw=.8)
        ax.axvline(0,color=shade,lw=1.1)
        for j,row in enumerate(parts):
            for i,(val,a,b) in enumerate(row):
                y = len(parts)-j-1+(.136 if i==0 else -.136)
                ax.plot([a,b],[y,y],lw=2,color=colors[i],solid_capstyle="round")
                ax.scatter([val],[y],s=50,marker=shapes[i],color=colors[i],edgecolor="white",lw=.75,zorder=4)
                ax.text(hi+.088*step,y,f"{val:+.{digits}f}",va="center",size=10.4,color=colors[i])
    panel(.165,.267,["只用保留价值","只用可塑性价值","上轮多轮保留","即时筛选","等量随机"],left,2)
    panel(.683,.211,["保留 · 旧任务最终","可塑性 · 额外学习量","可塑性 · 适应前","可塑性 · 适应后"],right,3)
    fig.text(.04,.056,"横线为按任务配对重抽的 95% 区间。每组 8 个操作任务，64 种顺序。可塑性核验使用选择之后才到达的下一项任务。",color=shade,size=10)
    fig.savefig(P.parent/"values.png",facecolor="white",dpi=136)
    plt.close(fig)


if __name__ == "__main__":
    draw()
