"""Draw contrasts at the two fixed checkpoints and the prespecified endpoint."""
import json
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from report import DATA


def draw():
    s = json.loads((DATA/"summary.json").read_text())["groups"]
    f = json.loads((DATA/"snapshots.json").read_text())
    styles = [(0, "主组", "#076D69", "o"), (1, "复核组", "#7B50AB", "D")]
    ink, muted, rail = "#16314A", "#486073", "#DFE7EE"
    fonts = {a.name for a in font_manager.fontManager.ttflist}
    font = next((a for a in ("PingFang SC","Hiragino Sans GB","Source Han Sans SC",
                             "Noto Sans CJK SC","Microsoft YaHei") if a in fonts), "sans-serif")
    plt.rcParams.update({"font.family":[font,"DejaVu Sans"], "text.color":ink,
                         "axes.unicode_minus":False, "xtick.color":muted})
    fig = plt.figure(figsize=(11.6,5.3))
    fig.text(.044,.891,"选中的经验能把优势带到学完以后吗？",fontsize=18,weight="bold")
    fig.text(.044,.806,"同一批 5 个新服务，比较延迟筛选和随机写入各 6 条经验的整段正确率差。",fontsize=11.3,color=muted)
    for i, label, col, marker in styles:
        x = .755 + i*.095
        fig.add_artist(Line2D([x],[.907],transform=fig.transFigure,linestyle="none",marker=marker,
                              markersize=7,color=col))
        fig.text(x+.014,.894,label,fontsize=10.7,color=col)
    ax = fig.add_axes([.29,.226,.522,.493])
    ax.set_xlim(-1.,2.55)
    ax.set_ylim(-.55,2.55)
    ax.set_yticks([])
    ax.set_xticks([-1,-.5,0,.5,1,1.5,2,2.5])
    ax.tick_params(length=0,pad=6,labelsize=9.7)
    ax.grid(axis="x",color=rail,lw=.8,zorder=0)
    ax.axvspan(-1,0, color="#F6F8FA",zorder=-1)
    ax.axvline(0, color=muted,lw=1.2)
    ax.spines[:].set_visible(False)
    for j,(title,detail) in enumerate([
            ("接触新服务之前","固定在筛选完成时"),
            ("每项服务刚学完","预设主评测时点"),
            ("全部服务学完后","固定在最后一次更新后")]):
        y = 2-j
        fy = .226+.493*(y+.55)/3.10
        fig.text(.044,fy+.007,title,size=12.1,weight="bold")
        fig.text(.044,fy-.038,detail,size=9.6,color=muted)
        for i, _, col, marker in styles:
            val, lo, hi = [f[i]["at3"]["far"]["joint_lift"],
                           s[i]["joint"]["distant"]["delay_minus_random"],
                           f[i]["at8"]["far"]["joint_lift"]][j]
            dy = .14 if i == 0 else -.14
            ax.plot([lo,hi],[y+dy,y+dy],lw=2.4,color=col,solid_capstyle="round")
            ax.scatter([val],[y+dy],s=57,marker=marker,color=col,edgecolor="white",lw=.95,zorder=4)
            ax.text(2.69,y+dy,f"{val:+.2f}",size=11.6,weight="bold",va="center",color=col)
    for y in [.758,.14]:
        fig.add_artist(Line2D([.044,.956],[y,y],color=rail,lw=1.))
    fig.text(.044,.062,"单位为百分点。横线为按 9 个来源服务配对重抽的 95% 区间。首行是事后追加检查，复核组下界约为 0。",size=10,color=muted)
    fig.savefig(DATA.parent/"transfer.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
