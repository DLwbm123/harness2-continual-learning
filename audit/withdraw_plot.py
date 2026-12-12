from withdraw import audit
from pathlib import Path
from matplotlib import use
use("Agg")
from matplotlib import font_manager,pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

values=audit()
fontlist={f.name for f in font_manager.fontManager.ttflist}
font=next(f for f in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Source Han Sans SC") if f in fontlist)
ink="#153247"
sub="#526879"
p={"short":"#187464","restore":"#AD5522"}
names=["BANKING77","CLINC150","CLINC150"]
keys=["动态队列 / 两版全对","稳定领域 / 精确意图","动态队列 / 两版全对"]
plt.rcParams.update({"axes.labelcolor":sub,"xtick.color":sub,"ytick.color":sub,"text.color":ink,"font.size":10.8,
                     "font.family":font,"axes.unicode_minus":False,"axes.axisbelow":True})
fig=plt.figure(figsize=(13,6.45))
fig.text(.046,.917,"学习时提供完整目录，交付时还需要保留多少？",fontsize=20,weight="bold")
fig.text(.047,.852,"每项实验都在 7 个学习时点复核同一批请求。每行只比较相同任务、相同请求和评分协议下的差值。",fontsize=11.8,color=sub)
fig.add_artist(Line2D([.045,.952],[.812,.812],color="#D9E5E8"))
fig.text(.047,.749,"任务与指标",fontsize=13.5,weight="bold")
fig.text(.248,.749,"相对始终读长目录的正确率变化",fontsize=13.5,weight="bold")
fig.text(.706,.749,"部署前向耗时占长目录的比例",fontsize=13.5,weight="bold")
a=fig.add_axes([.253,.260,.345,.446])
b=fig.add_axes([.710,.260,.207,.446])
for ax in [a,b]:
    ax.set_ylim(-.60,2.6)
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.grid(axis="x",color="#DFE6E7",lw=.7)
    ax.tick_params(length=0,pad=5)
    for level in [.5,1.5]:
        ax.axhline(level,color="#DDE7E9",lw=.8)
a.set_xlim(-4.8,3.2)
a.set_xticks([-4,-3,-2,-1,0,1,2,3])
a.axvline(0,c="#557587",lw=1)
a.axvline(-1,c="#9E7766",lw=1.1,ls="--")
a.set_xlabel("百分点",labelpad=4)
b.set_xlim(0,.5)
b.set_xticks([0,.1,.2,.3,.4,.5])
b.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x*100:.0f}%"))
for j,(n,d) in enumerate(values.items()):
    yy=2-j
    y=.260+(yy+.6)*.446/3.2
    fig.text(.046,y+.008,names[j],fontsize=12.7,weight="bold")
    fig.text(.046,y-.03,keys[j],fontsize=10,color=sub)
    for row,dy in (("short",.14),("restore",-.14)):
        record=d["evidence"]
        if row=="short":
            x,low,high=record["diff"]["short-long"]
        else:
            x,low,high=d["restore_long"]
        v=d["relative"][row]
        a.errorbar([100*x],[yy+dy],xerr=[[100*(x-low)],[100*(high-x)]],
                   fmt="o" if row=="short" else "s",color=p[row],capsize=4,markersize=5.8,lw=1.95)
        a.text(3.47,yy+dy,f"{x*100:+.2f}",color=p[row],va="center",fontsize=10.8)
        b.barh(yy+dy,v,height=.19,color=p[row])
        b.text(v+.016,yy+dy,f"{100*v:.1f}%",va="center",color=p[row])
legend=[Line2D([0],[0],lw=2.2,color=p[k],marker=m,label=text)
        for k,m,text in (("short","o","只走短请求"),("restore","s","低分差的约 20% 再读目录"))]
legend.append(Line2D([0],[0],color="#9E7766",lw=1.2,ls="--",label="预设非劣界  -1 个百分点"))
fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.5,.073),frameon=False,ncol=3,columnspacing=3)
fig.text(.047,.039,"区间按银行意图或服务领域成块配对重抽。耗时包含回查前向，未计历史提取、参数拟合和独立评分。数据来自阶段 64 的开发集与阶段 69 的验证集。",fontsize=9.4,color=sub)
fig.savefig(Path(__file__).with_name("withdraw.png"),dpi=145)
