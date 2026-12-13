"""Plot the two paired comparisons without pooling the benchmarks."""
from report import P
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
import json


def draw():
    s=json.loads((P/"summary.json").read_text())
    keys=["dialog0","dialog1","paper_development","paper_replication",
          "all_development","all_replication","four_development","four_replication"]
    labels=["对话任务    主组","                   复核","三科原顺序   主评分","                     复核",
            "三科全排列   主评分","                     复核","四科全排列   主评分","                     复核"]
    fonts={a.name for a in font_manager.fontManager.ttflist}
    font=next((a for a in ("PingFang SC","Hiragino Sans GB","Source Han Sans SC","Noto Sans CJK SC",
               "Microsoft YaHei","WenQuanYi Micro Hei") if a in fonts),"sans-serif")
    ink,shade,light="#15334B","#51677B","#DBE4EB"
    plt.rcParams.update({"font.family":[font,"DejaVu Sans"],"text.color":ink,"axes.unicode_minus":False,
                         "xtick.color":shade,"ytick.color":ink})
    fig=plt.figure(figsize=(12.4,6.2))
    fig.text(.045,.91,"用经验估值选择更新路径，最终表现有提高吗？",size=19,weight="bold")
    fig.text(.045,.846,"点为等任务权重的最终正确率差，横线为配对重抽的 95% 区间。正值表示加入跨任务估值后表现更好。",size=11.3,color=shade)
    yy=[7.8,6.85,5.55,4.6,3.3,2.35,1.05,.1]
    for x,name,arm in [(.22,"相对每次都更新流程和参数","Both"),(.63,"相对只按当前任务的证据选路","Local")]:
        ax=fig.add_axes([x,.215,.289,.492])
        fig.text(x,.76,name,size=13.2,weight="bold")
        ax.spines[:].set_visible(False)
        ax.set_xlim(-5,3.5)
        ax.set_ylim(-.46,8.4)
        ax.set_xticks([-4,-2,0,2])
        ax.set_yticks(yy,labels if arm=="Both" else [""]*len(yy))
        ax.tick_params(axis="both",length=0,pad=9,labelsize=10.7)
        ax.grid(axis="x",color=light,lw=.78)
        ax.axvline(0,color=shade,lw=1.1)
        ax.set_xlabel("百分点",color=shade,size=10.5,labelpad=4)
        for y,key in zip(yy,keys):
            mid,lo,hi=s[key]["arms"][arm]["diff"]
            color="#147469" if mid>0 else "#B34D32"
            ax.plot([lo,hi],[y,y],lw=2.0,color=color,solid_capstyle="round")
            ax.scatter([mid],[y],s=55,color=color,zorder=5,edgecolor="white",linewidth=.85)
            ax.text(3.75,y,f"{mid:+.2f}",color=color,size=10.6,va="center")
    for y in (.809,.121):
        fig.add_artist(Line2D([.045,.961],[y,y],color=light,lw=.8))
    fig.text(.045,.061,"对话按服务重抽，MedMCQA 按学科内的题目重抽。原顺序为解剖、生化、口腔。全排列复用评分题，属于敏感性分析。",size=10.3,color=shade)
    fig.savefig(P.parent/"paired.png",dpi=160,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw()
