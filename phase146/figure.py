"""Plot the two cohorts separately and decompose the paired-field effect."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
d=json.loads((HERE/"recorded"/"summary.json").read_text())
families={v.name for v in font_manager.fontManager.ttflist}
face=next((v for v in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei")
           if v in families),"sans-serif")
ink,grey,hair="#132F43","#496475","#D6E1E6"
teal,clay,blue="#007868","#B45124","#295B92"
plt.rcParams.update({"font.family":[face,"DejaVu Sans"],"axes.unicode_minus":False,"text.color":ink,
                     "xtick.color":grey,"ytick.color":ink})
fig=plt.figure(figsize=(13.8,6.7))
def label(x,y,s,sz=11,col=ink,b=False,align="left"):
    fig.text(x,y,s,fontsize=sz,color=col,fontweight="bold" if b else "normal",ha=align,va="center")
def line(x,y,u,v):
    fig.add_artist(Line2D([x,u],[y,v],transform=fig.transFigure,color=hair,lw=1))
def box(x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=col,ec="none",zorder=-1))
sides=json.loads((HERE/"recorded/sides.json").read_text())
groups=d["groups"]
label(.038,.921,"保留易混角色后，跨任务提升未在两组中稳定复现",20,ink,True)
label(.039,.854,"撤去经验后的整段正确率变化，相对普通学习，单位为百分点。误差线按操作配对重抽，仅主测用于验收。",11.6,grey)
line(.038,.804,.962,.804)
label(.038,.749,"两批对话的分组差值与 95% 区间",13.5,ink,True)
for x,col,title in ((.37,teal,"无 GT"),(.465,blue,"GT 选样")):
    box(x,.742,.009,.014,col)
    label(x+.015,.75,title,10.6,col)
ax=fig.add_axes([.174,.197,.356,.481])
ax.set_ylim(-.53,3.55)
ax.set_xlim(-.84,2.53)
ax.set_yticks([])
ax.set_xticks([-.5,0,.5,1,1.5,2])
ax.tick_params(axis="x",labelsize=10,length=0,pad=8)
for obj in ax.spines.values():
    obj.set_visible(False)
for x in (-.5,0,.5,1,1.5,2):
    ax.axvline(x,color=grey if x==0 else hair,lw=1 if x==0 else .6,zorder=0)
for i,(key,heading) in enumerate((("second","主测 · 220 段"),("first","补充 · 177 段"))):
    for j,g in enumerate(groups):
        y=3-(2*i+j)
        mid=.197+.481*(y+.53)/4.08
        label(.04,mid+.017,heading,10,grey)
        label(.04,mid-.019,("主组","复核组")[j],11.5,ink,True)
        for l,(arm,col) in enumerate((("link",teal),("gt_link",blue))):
            v=g["pools"][key]["effects"][arm+"-base"]
            z=y+.17*(1-2*l)
            lo,hi=v["ci"]
            ax.plot([lo,hi],[z,z],color=col,lw=1.8)
            ax.scatter([v["mean"]],[z],color=col,s=46,ec="white",lw=.8,zorder=4)
            txt=f"{v['mean']:+.2f}" if v["mean"] else "0.00"
            ax.text(max(hi+.08,.63),z,txt,ha="left",va="center",fontsize=10,color=col)
line(.556,.745,.556,.158)
label(.59,.75,"无 GT 分支在成对角色上的变化",13.5,ink,True)
label(.59,.689,"只统计恰好提供一个角色的回合",10.5,grey)
for i,(k,name) in enumerate((("second","主测"),("first","补充复核"))):
    x=.826+.097*i
    label(x,.601,name,11,grey,True,"center")
    rates=d["combined"]["role"][k]
    def joint(arm):
        return sum(g[arm]["all"]["joint_rate"] for g in sides[k])/2
    delta=[rates["link"][key]-rates["base"][key] for key in ("early","miss")]
    delta.append(joint("link")-joint("base"))
    for r,(title,value) in enumerate(zip(("把未给的判为已给","漏掉已给的","两个角色都判断正确"),delta)):
        y=.513-.098*r
        if i==0:
            if r==2:
                box(.58,y-.04,.381,.08,"#EDF4F5")
            label(.59,y,title,11.5,ink,r==2)
        good=value>0 if r==2 else value<0
        label(x,y,f"{value:+.3f}",12,teal if good else clay,True,"center")
label(.59,.202,"绿色表示改善，棕色表示退步。",10.5,grey)
line(.038,.111,.962,.111)
label(.038,.063,"主测取同一对话切换到第二种服务后的任务。补充复核沿用已冻结的权重，检查相同十种操作作为首项服务时的表现。",10.6,grey)
fig.savefig(HERE/"effects.png",dpi=135,facecolor="white")
