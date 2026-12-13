"""Plot native measured changes, then separate terminal replay and fixed-volume evidence."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"phase102"))
from figure import colors
from task_robustness import align,G
from measure101 import contrast
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,MaxNLocator


def read(stage):
    return json.loads((ROOT/f"phase{stage}/recorded/summary.json").read_text())


def native(stage):
    s=read(stage)["arms"]["native"]
    z,_=align(stage)
    a=z[...,1:].mean(3)-z[...,0]
    shift=a[:,1:]-a[:,1:4].mean(1,keepdims=True)
    lr=[contrast(shift[:,j])["interval"] for j in range(G-1)]
    assert np.isclose(np.mean(lr[-3:],0)[0],s["effects"]["L"]["long_short"]["interval"][0])
    return np.asarray(lr)*100,np.array([v["interval"] for v in s["by_lag"]])*100


def start(title,subtitle):
    fig=plt.figure(figsize=(12.4,6.4))
    fig.text(.045,.915,title,weight="bold",fontsize=20)
    fig.text(.045,.852,subtitle,color=slate,size=11.5)
    for y in (.795,.175):
        fig.add_artist(Line2D([.045,.955],[y,y],lw=.9,color=rule))
    return fig


def panel(fig,x,name,caption):
    fig.text(x,.732,name,fontsize=14,weight="bold")
    fig.text(x,.675,caption,color=slate,fontsize=10.7)
    ax=fig.add_axes([x+.046,.302,.377,.32])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,labelsize=10)
    ax.yaxis.grid(True,color=rule,lw=.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}".replace("-","−")))
    ax.yaxis.set_major_locator(MaxNLocator(5,min_n_ticks=4))
    return ax


def line(ax,x,v,c,marker,band=True):
    if band:
        ax.fill_between(x,v[:,1],v[:,2],lw=0,color=c,alpha=.10)
    ax.plot(x,v[:,0] if band else v,color=c,lw=2.1,marker=marker,ms=4.4,markeredgewidth=.6)


def controls():
    fig=start("经历更多任务后，新任务学得更快吗？旧任务还记得吗？",
          "CLINC150  ·  10 个领域轮转  ·  两套方案各 100 条顺序  ·  每套 29.4 万次原生模型输出")
    new=panel(fig,.045,"新任务的适应收益","相对已学 1–3 个领域的平均值，百分点")
    old=panel(fig,.526,"旧任务的准确率变化","相对该领域刚学完时，百分点")
    x=np.arange(1,10)
    for ax,caption in [(new,"学习新任务前，已经学过几个领域"),(old,"该任务学完以后，又学了几个领域")]:
        ax.set(xlim=(.72,9.28),xticks=x)
        ax.axhline(0,color=slate,lw=1)
        ax.set_xlabel(caption,labelpad=8,color=slate,fontsize=10.6)
    for i,(stage,label,color,marker) in enumerate([(102,"原受限修订",red,"s"),(107,"迁移规则与局部读出，连续时段",teal,"o")]):
        a,r=native(stage)
        line(new,x,a,color,marker)
        line(old,x,r,color,marker)
        xx=[.045,.21][i]
        fig.add_artist(Line2D([xx,xx+.027],[.123]*2,lw=2.3,color=color,marker=marker,markevery=[0],ms=5))
        fig.text(xx+.036,.113,label,color=color,weight="bold",size=10.6)
    fig.text(.53,.113,"阴影为按 10 个领域配对重抽的 95% 区间。",color=slate,fontsize=10.6)
    fig.text(.045,.044,"适应收益为 8、32、128 条反馈后的平均准确率减起点。两套方案的训练抽样和可用信息不同。间隔越长，初次学习位置越早。",color=slate,fontsize=10.1)
    fig.savefig(ROOT/"audit/task_speed.png",dpi=165,facecolor="white")
    plt.close(fig)


def efficiency():
    a=read(108)["arms"]["last16"]
    b=read(109)["effects"]
    fig=start("同样的准确率，需要多少新反馈？",
          "每 8 条检查一次，达到阈值后所有后续测量都要保持达标。尚未达到的任务按 128 条计入均值。")
    new=panel(fig,.045,"经历越长，新任务越快吗？","历史每增加一个领域，多 128 条请求。纵轴为反馈条数。")
    vol=panel(fig,.526,"固定 1,152 条历史，来源更广有用吗？","9 个学习单元和 216 次长输入相同。纵轴为反馈条数。")
    x=np.arange(1,10)
    for i,(tau,color,marker) in enumerate([(50,teal,"o"),(70,"#345E9F","s")]):
        key=str(tau)
        count=np.array(a["until"][key]["stable"]["count"]["means"])
        equal=np.array(b["time"+key]["real"]["means"])
        line(new,x,count[1:],color,marker,False)
        line(vol,np.array([1,3,9]),equal,color,marker,False)
        xx=.045+i*.18
        fig.add_artist(Line2D([xx,xx+.027],[.123]*2,lw=2.3,color=color,marker=marker,markevery=[0],ms=5))
        fig.text(xx+.036,.113,f"持续达到 {tau}%",weight="bold",color=color,fontsize=10.6)
    lower,upper=min(p.get_ylim()[0] for p in (new,vol)),max(p.get_ylim()[1] for p in (new,vol))
    for ax,marks in [(new,x),(vol,[1,3,9])]:
        ax.set(xlim=(.72,9.28),ylim=(lower-2,upper+2),xticks=marks)
        ax.set_xlabel("历史涉及的不同领域数",labelpad=8,color=slate,fontsize=10.6)
    fig.text(.526,.113,"反馈需求越低越好。须同时看达标率与配对差的区间。",color=slate,fontsize=10.2)
    fig.text(.045,.044,"两组均按连续时段用最近 16 条请求选择局部读出，使用相同开发集和新顺序，复用冻结前向并重算末层。每个点先计单任务时间再求平均。",color=slate,fontsize=10.1)
    fig.savefig(ROOT/"audit/task_budget.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    dark,slate,rule,red,teal=colors()
    controls()
    if (ROOT/"phase109/recorded/summary.json").exists():
        efficiency()
