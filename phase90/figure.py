"""Effects of the same two-stage change at different points in a task stream."""
from rules90 import HERE
from matplotlib import use
use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
import json

def make():
    data=json.loads((HERE/"recorded"/"summary.json").read_text())["worlds"]
    fonts={f.name for f in font_manager.fontManager.ttflist}
    chosen=next(f for f in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Source Han Sans SC") if f in fonts)
    dark,teal,rust,gray,light="#102F42","#0C756B","#A44523","#4A6171","#DDE6E9"
    plt.rcParams.update({"font.family":chosen,"axes.unicode_minus":False,"text.color":dark,"font.size":11})
    fig=plt.figure(figsize=(12,6.5))
    fig.text(.04,.908,"旧经验何时能帮上忙？",size=21,weight="bold")
    fig.text(.04,.853,"CLINC150 训练流   /   3 种重排   /   数据按到达时计分，预测要在连续两版队列中都分对",color=gray)
    def line(y):
        fig.add_artist(Line2D([.04,.96],[y,y],lw=1,color=light,zorder=0))
    line(.817)
    for x,text in [(.04,"用户到达方式"),(.246,"旧方法"),(.331,"新方法"),(.468,"新方法减旧方法，百分点"),(.797,"配对差及 95% 区间")]:
        fig.text(x,.753,text,weight="bold")
    low,high=-4,10
    def loc(u):
        return .426+.343*(u-low)/(high-low)
    for x in range(low,high+1,2):
        fig.add_artist(Line2D([loc(x)]*2,[.24,.719],lw=1,color=gray if x==0 else light))
        fig.text(loc(x),.195,str(x),ha="center",color=gray,fontsize=10)
    entries=[("solo","repeat","单领域重访"),("pair","repeat","双领域全部重访"),
             ("pair","second","　首次重访"),("pair","third","　再次重访"),
             ("overlap","early","新领域中夹杂的旧用户"),("overlap","new_context","同批新用户"),
             ("overlap","late","其后的重访")]
    for (world,group,title),h in zip(entries,[.675,.596,.533,.47,.386,.322,.258],strict=True):
        r=data[world]["summary"][group]
        delta,a,b=[100*v for v in r["diff"]["both-original"]]
        tone=teal if delta>0 else rust
        assert a>=low and b<=high
        fig.text(.04,h,title,va="center")
        for x,arm in ((.246,"original"),(.331,"both")):
            fig.text(x,h,f"{r['correct'][arm]*100/r['n']:.2f}%",va="center",color=gray if arm=="original" else dark)
        fig.add_artist(Line2D([loc(a),loc(b)],[h,h],lw=2.15,color=tone,zorder=3))
        fig.add_artist(Line2D([loc(delta)],[h],marker="o",ms=7,mfc=tone,mec="white",mew=1))
        fig.text(.799,h,f"{delta:+.2f}  [{a:+.2f}, {b:+.2f}]",color=tone,va="center",weight="bold")
    line(.155)
    fig.text(.04,.096,"新方法用工作区以往回执支持的意图来限制慢参数修订，另按已到达的请求决定是否临时启用旧知识。",color=dark)
    fig.text(.04,.048,"旧方法是第 87 阶段的联合读出。以 10 个来源领域成块重抽，不把用户重排当作新增样本。红色和绿色表示点估计的方向。",color=gray,size=10.5)
    fig.savefig(HERE/"visits.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    make()
