"""Plot the paired rule effect, separately from comparison with the unadapted solver."""
from design import HERE
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

def draw():
    fonts={a.name for a in font_manager.fontManager.ttflist}
    font=next((a for a in ("PingFang SC","Hiragino Sans GB","Source Han Sans SC","Noto Sans CJK SC",
                  "Microsoft YaHei","WenQuanYi Micro Hei") if a in fonts),"sans-serif")
    blue,red,black,gray,light="#10685E","#AE472F","#102F44","#50657B","#DCE4EB"
    plt.rcParams.update({"font.family":[font,"DejaVu Sans"],"text.color":black,"axes.unicode_minus":False,
                         "xtick.color":gray,"ytick.color":gray})
    s=json.loads((HERE/"recorded/summary.json").read_text())
    f=plt.figure(figsize=(12.8,6.3),layout=None)
    f.text(.045,.915,"学过三科后，写入规则能帮助第四科吗？",size=20,weight="bold")
    f.text(.045,.85,"MedMCQA  ·  解剖、生化、口腔、药理轮流作为第四科  ·  8 组学习题，每组 24 种顺序  ·  同科连续到达",size=11.3,color=gray)
    for y in (.803,.17):
        f.add_artist(Line2D([.045,.955],[y,y],color=light,lw=.9))
    f.text(.045,.74,"迁移规则相对独立学习的准确率差",size=13.5,weight="bold")
    f.text(.541,.74,"结果对题目抽样有多敏感？",size=13.5,weight="bold")
    f.text(.045,.681,"每一档只改变历史写入系数，正值有利，单位为百分点",size=10.4,color=gray)
    f.text(.541,.681,"同一题配对，横线为科内重抽的 95% 区间，单位为百分点",size=10.4,color=gray)
    a=f.add_axes([.087,.301,.387,.32])
    b=f.add_axes([.657,.301,.29,.32])
    keys=["current_independent","additional_gain","volume_current","retention"]
    for ax in [a,b]:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6,labelsize=10)
    a.set_xticks([0,16,32,48,64,80,96,112,128])
    a.set_xlim([-3,131])
    a.set_xlabel("第四科已收到的反馈条数",labelpad=7,color=gray,fontsize=10.5)
    a.grid(axis="y",color=light,lw=.8)
    a.axhline(0,color=gray,lw=1.)
    b.set_yticks([3,2,1,0],["迁移减独立","扣起点增量之差","同量三科减一科","旧科变化"])
    b.set_ylim([-.47,3.47])
    b.set_xlim([-1.2,.65])
    b.set_xticks([-1,-.5,0,.5])
    b.grid(axis="x",color=light,lw=.8)
    b.axvline(0,color=gray,lw=1.)
    for m,(tag,c,mark,name) in enumerate([("development",blue,"o","开发评分 768 题"),("confirmation",red,"s","独立复核 256 题")]):
        r=s[tag]["continuous"]
        v=np.array(r["curves"])[3]
        gap=v[:,3]-v[:,2]
        a.plot(np.arange(0,129,8),gap,lw=2,color=c,marker=mark,markersize=4.4)
        for k,key in enumerate(keys):
            x=r["retention"]["current"]["diff"] if k==3 else r["effects"][key]
            center=x["mean"]
            y=3-k+.133*(1-2*m)
            b.hlines(y,*x["item"],lw=1.8,color=c)
            b.plot([center],[y],mark,ms=5,color=c)
        pos=.045+.205*m
        f.add_artist(Line2D([pos,pos+.022],[.116,.116],lw=2,color=c,marker=mark,markevery=[0],markersize=5))
        f.text(pos+.032,.106,name,color=c,size=10.8,weight="bold")
    a.set_ylim(min(-1.15,a.get_ylim()[0]),max(.55,a.get_ylim()[1]))
    f.text(.51,.106,"第四科的主差为 16 个预算的平均值，两组区间都包含零。",color=gray,size=10.6)
    f.text(.045,.042,"扣起点增量之差比较学过三科和一科后的适应收益。同量对照匹配了 384 条历史反馈。旧科变化为跨科迁移方案下流末减刚学完。",color=gray,size=10.1)
    f.savefig(HERE/"transfer.png",dpi=135,facecolor="white")
    plt.close(f)
if __name__=="__main__":draw()
