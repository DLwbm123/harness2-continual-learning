"""Native learning efficiency and retention, computed on the same user probes."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE=Path(__file__).resolve().parent


def colors():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    choice=next((f for f in ("PingFang SC","Hiragino Sans GB","Source Han Sans SC","Noto Sans CJK SC",
                               "Microsoft YaHei","WenQuanYi Micro Hei") if f in fonts), "sans-serif")
    plt.rcParams.update({"font.family":[choice,"DejaVu Sans"],"font.size":11,"text.color":"#142F43","axes.unicode_minus":False,
                         "xtick.color":"#506579","ytick.color":"#506579"})
    return "#112C40","#506579","#DCE4EB","#B64A32","#006B61"


def num(x):
    return f"{x:+.2f}".replace("-","−")


def main():
    s=json.loads((HERE/"recorded/summary.json").read_text())
    d=s["arms"]["native"]
    dark,slate,rule,red,teal=colors()
    a=np.array(d["curves"])*100
    old=np.array([x["interval"] for x in d["by_lag"]])*100
    x=np.arange(1,10)
    slope=np.array(d["effects"]["L"]["slope"]["interval"])*100
    f=plt.figure(figsize=(12.6,6.4))
    f.text(.046,.925,"先学过更多领域，适应新领域的速度有什么变化？",fontsize=20,weight="bold")
    f.text(.046,.86,"CLINC150     /     10 个自然领域轮流作为目标     /     100 条学习顺序     /     2,984 条不同验证请求     /     实际模型代号",color=slate)
    for y in (.815,.176):
        f.add_artist(Line2D([.046,.954],[y,y],lw=.9,color=rule))
    f.text(.046,.749,"新领域  ·  相同反馈量的准确率",size=14,weight="bold")
    f.text(.567,.749,"旧领域  ·  相对刚学完的变化",size=14,weight="bold")
    f.text(.046,.695,"长历史减短历史，单位为百分点",color=slate)
    f.text(.567,.695,"从该领域学完到流末，单位为百分点",color=slate)
    left=f.add_axes([.055,.235,.456,.401])
    left.axis("off")
    left.set(xlim=(0,1),ylim=(-.55,4.6))
    for pos,title in zip([.011,.32,.565,.91],["新反馈","先学 1–3 域","先学 7–9 域","差值"]):
        left.text(pos,4.06,title,ha="left" if pos<.1 else "center",color=slate,weight="bold")
    for i,k in enumerate((0,8,32,128)):
        u,v=a[1:4,i].mean(),a[7:,i].mean()
        yy=3.1-i
        left.axhline(yy+.64,color=rule,lw=.85)
        left.text(.011,yy,str(k)+" 条",size=12)
        left.text(.32,yy,f"{u:.2f}%",size=13,ha="center")
        left.text(.565,yy,f"{v:.2f}%",size=13,ha="center")
        left.text(.91,yy,num(v-u),ha="center",weight="bold",size=13,color=red if v<u else teal)
    right=f.add_axes([.615,.297,.335,.344])
    right.spines[:].set_visible(False)
    right.tick_params(length=0,pad=7)
    right.yaxis.grid(True,color=rule,lw=.8)
    right.set_axisbelow(True)
    right.axhline(0,c=slate,lw=1)
    right.fill_between(x,old[:,1],old[:,2],color=red,alpha=.13,lw=0)
    right.plot(x,old[:,0],marker="o",lw=2.4,ms=5,color=red)
    right.set(xlim=(.75,9.35),xticks=x)
    right.set_ylim(min(-2.,old[:,1].min()-.65),max(1.,old[:,2].max()+.5))
    right.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}".replace("-","−")))
    right.set_xlabel("之后又学了几个领域",labelpad=8,color=slate)
    f.text(.046,.106,"扣除零反馈起点，每多一个先前领域，平均适应收益变化 "+num(slope[0])+" 点。旧领域的流末净变化为 "+num(100*d["final_minus_first"]["interval"][0])+" 点。",size=11.2)
    f.text(.046,.048,"阴影为按目标领域配对重抽的 95% 经验区间。间隔越长，所测领域的首次出现位置越早。重复问题不增加独立样本量。",size=10.3,color=slate)
    f.savefig(HERE/"native.png",dpi=160,facecolor="white")
    plt.close(f)


if __name__=="__main__":
    main()
