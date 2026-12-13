"""Paired task intervals and per-service heterogeneity for the final evaluation."""
import json
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from report import P


def draw():
    reports = json.loads((P/"summary.json").read_text())["groups"]
    colors = ("#006F6A","#8151A6")
    marks = ("o","D")
    ink, shade, light = "#15334B","#53677B","#DBE4EB"
    fonts = {a.name for a in font_manager.fontManager.ttflist}
    family = next((f for f in ("PingFang SC","Hiragino Sans GB","Source Han Sans SC",
                               "Noto Sans CJK SC","Microsoft YaHei") if f in fonts),"sans-serif")
    plt.rcParams.update({"font.family":[family,"DejaVu Sans"],"text.color":ink,"axes.unicode_minus":False,
                         "xtick.color":shade,"ytick.color":ink})
    fig = plt.figure(figsize=(13.1,6.4))
    fig.text(.043,.898,"多轮更新后筛选经验，最终表现如何？",size=18.5,weight="bold")
    fig.text(.043,.826,"点为整段正确率差，向右表示多轮保留更好。左图横线为按任务配对重抽的 95% 区间。",size=11,color=shade)
    for i,label in enumerate(("主组","复核组")):
        x=.787+.086*i
        fig.add_artist(Line2D([x],[.911],marker=marks[i],markersize=7.8,linestyle="none",
                              color=colors[i],transform=fig.transFigure))
        fig.text(x+.012,.900,label,size=11,color=colors[i])
    fig.text(.043,.725,"不同筛选规则的比较",size=13.3,weight="bold")
    fig.text(.539,.725,"各项任务相对原延迟筛选的差值",size=13.3,weight="bold")
    a = fig.add_axes([.16,.22,.286,.455])
    b = fig.add_axes([.668,.22,.255,.455])
    for ax, labels, lim, ticks in [
            (a,["原延迟筛选","随机选 6 条","即时筛选","全写 24 条"],(-6.3,1.7),[-6,-4,-2,0,1]),
            (b,["公交","活动","航班","电影","餐厅","本地服务","旅行","天气 / 租车"],(-.9,3.2),[0,1,2,3])]:
        ax.spines[:].set_visible(False)
        ax.set_xlim(*lim)
        ax.set_ylim(-.5,len(labels)-.5)
        ax.set_yticks(list(range(len(labels)))[::-1], labels)
        ax.set_xticks(ticks)
        ax.tick_params(axis="both",length=0,pad=8,labelsize=10.6)
        ax.grid(axis="x",color=light,lw=.65)
        ax.axvline(0,color=shade,lw=1.1)
        ax.set_xlabel("百分点",size=10,color=shade,labelpad=5)
    for i,r in enumerate(reports):
        contrasts = r["final"]["contrasts"]
        for j,name in enumerate(("delay","random","immediate","all")):
            val,lo,hi = contrasts[name]["ci"]
            y=3-j+(.135 if i==0 else -.135)
            a.plot([lo,hi],[y,y],lw=2.15,color=colors[i],solid_capstyle="round")
            a.scatter(val,y,marker=marks[i],s=52,color=colors[i],edgecolor="white",lw=.9,zorder=3)
            a.text(1.99,y,f"{val:+.2f}",va="center",size=10.2,color=colors[i])
        for j,val in enumerate(contrasts["delay"]["task"]):
            y=7-j+(.135 if i==0 else -.135)
            b.plot([0,val],[y,y],color=colors[i],lw=2,alpha=.6)
            b.scatter(val,y,marker=marks[i],s=43,color=colors[i],edgecolor="white",lw=.8,zorder=3)
            if j==2:
                b.text(val+.09,y,f"{val:+.2f}",va="center",size=9.1,color=colors[i])
    for y in (.787,.105):
        fig.add_artist(Line2D([.043,.96],[y,y],color=light,lw=.85))
    fig.text(.043,.046,"每组 8 个任务，64 种到达顺序。每轮从 24 条候选中选 6 条，连续 5 轮。全写对照的候选写入量是固定筛选的 4 倍。",size=10,color=shade)
    fig.savefig(P.parent/"final.png",facecolor="white",dpi=136)
    plt.close(fig)


if __name__ == "__main__":
    draw()
