"""Net gains versus the protected-target control, grouped by source and visit."""
from pathlib import Path
import json
from matplotlib import use
use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
NAMES=("银行","信用卡","餐饮","居家","交通","旅行","日常工具","工作","闲聊","助手设置")


def main():
    s=json.loads((HERE/"recorded"/"summary.json").read_text())
    keys=list(s["summary"]["repeat"]["correct"])
    def net(a):
        return a[keys.index("renew")]-a[keys.index("safe")]
    rows=s["by_domain"]
    idx=sorted(range(10),key=lambda j:-net(rows["repeat"][str(j)]))
    totals=[sum(net(a) for a in rows[g].values()) for g in ("second","third","repeat")]
    assert totals[2]==sum(totals[:2])
    fonts={f.name for f in font_manager.fontManager.ttflist}
    chosen=next(f for f in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Source Han Sans SC") if f in fonts)
    ink,gray,rule="#102F42","#456177","#DFE7EB"
    early,late,red="#597EA8","#0B776B","#AA4122"
    plt.rcParams.update({"font.family":chosen,"axes.unicode_minus":False,"text.color":ink,"font.size":11})
    fig=plt.figure(figsize=(10.6,6.3))
    def line(y):
        fig.add_artist(Line2D([.045,.955],[y,y],color=rule,lw=.95))
    def bar(y,a,b,c):
        fig.add_artist(Line2D([.248+a*.00375,.248+b*.00375],[y,y],color=c,lw=10,solid_capstyle="butt"))
    fig.text(.045,.908,f"重访净多答对 {totals[2]} 次，主要来自第二次重访",weight="bold",size=20)
    fig.text(.045,.853,"CLINC150 双领域混合     /     3 次重排     /     在相同的接管决定下，比较跨版本放行与原保护方案",color=gray)
    line(.819)
    fig.text(.045,.754,"来源领域",weight="bold")
    bar(.764,0,8,early)
    fig.text(.293,.754,f"首次重访   +{totals[0]}",color=early)
    bar(.764,59,67,late)
    fig.text(.514,.754,f"第二次重访   +{totals[1]}",color=late)
    fig.text(.953,.754,"两次合计",ha="right",weight="bold")
    fig.add_artist(Line2D([.248,.248],[.194,.72],color=rule,lw=1))
    for i,j in enumerate(idx):
        a,b,c=(net(rows[g][str(j)]) for g in ("second","third","repeat"))
        assert a+b==c and a>=0 and (b>=0 or not a)
        y=.693-.052*i
        if a:
            bar(y,0,a,early)
        if b:
            bar(y,a,c,late if b>=0 else red)
        fig.text(.045,y,NAMES[j],va="center",color=ink if c else gray)
        fig.text(.953,y,str(c) if c<=0 else f"+{c}",ha="right",va="center",
                 color=late if c>0 else red if c<0 else gray,weight="bold")
    line(.168)
    e=s["events"]["repeat"]
    fig.text(.045,.102,f"两版均派对才记一次。相对原保护方案，共修复 {e['rescued']} 次，损害 {e['harmed']} 次。条长为各领域正确数的净变化。")
    fig.text(.045,.048,"同一用户在三个顺序中重复出现。领域由评估端事后确定，运行时只见用户请求与历史队列回执。",color=gray)
    fig.savefig(HERE/"gains.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
