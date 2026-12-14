"""Separate which corrections are reliable from the effects on unseen operations."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
d=json.loads((HERE/"recorded"/"summary.json").read_text())
audit=json.loads((HERE/"recorded"/"judgments.json").read_text())["combined"]["repeated"]
families={v.name for v in font_manager.fontManager.ttflist}
face=next((v for v in ("PingFang SC","Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei")
           if v in families),"sans-serif")
ink,grey,hair="#112E42","#486372","#DDE5E8"
teal,clay,muted="#00756B","#AC4D20","#E9EFF2"
plt.rcParams.update({"font.family":[face,"DejaVu Sans"],"axes.unicode_minus":False,"text.color":ink,
                     "xtick.color":grey,"ytick.color":ink})
fig=plt.figure(figsize=(13.4,7.3))
def text(x,y,s,size=11,col=ink,bold=False,ha="left"):
    fig.text(x,y,s,fontsize=size,color=col,fontweight="bold" if bold else "normal",ha=ha,va="center")
def line(x,y,u,v):
    fig.add_artist(Line2D([x,u],[y,v],transform=fig.transFigure,color=hair,lw=1))
def rect(x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=col,ec="none",zorder=-1))
text(.035,.935,"无 GT 仲裁筛掉了无效纠正，新操作表现仍接近普通学习",19,bold=True)
text(.035,.87,"保持 R/P 选择和纠错样本不变。学完八项任务后，关闭历史经验，用同一中性提示和更新后的读出答题。",11.5,grey)
line(.035,.812,.965,.812)
line(.488,.192,.488,.765)
line(.035,.155,.965,.155)
text(.035,.75,"112 次冲突中，接纳了哪些纠正？",13.3,bold=True)
text(.035,.69,"按顺序累计。训练结束后用真值核对。",10.7,grey)
for x,col,title in ((.038,teal,"有效"),(.123,clay,"无效"),(.208,muted,"拒绝")):
    rect(x,.616,.011,.02,col)
    text(x+.017,.627,title,10.2,grey)
text(.458,.627,"有效 / 接纳",10.2,grey,ha="right")
for i,(name,label) in enumerate((("all","全部接纳"),("trial","只看试写"),("gate","三票仲裁"),("prefix","只看前缀*"),("oracle","真值裁决"))):
    y=.554-i*.078
    r=audit[name]
    a,b=int(r["tp"]),int(r["fp"])
    if name=="gate":
        rect(.03,y-.032,.442,.064,"#E4F4F1")
    text(.037,y,label,11,ink,name=="gate")
    x=.145
    for n,col in ((a,teal),(b,clay),(112-a-b,muted)):
        w=.231*n/112
        rect(x,y-.012,w,.024,col)
        x+=w
    text(.458,y,f"{a} / {a+b}",11,ink,name=="gate","right")
text(.514,.75,"八项未训练操作相对普通学习的增量",13.3,bold=True)
text(.514,.69,"184 段新对话，单位为百分点。横线为任务 95% 区间。",10.7,grey)
for j,(name,col,mark) in enumerate((("主组",teal,"o"),("复核组",clay,"D"))):
    x=.716+.108*j
    fig.add_artist(Line2D([x],[.627],ls="none",marker=mark,ms=6.5,color=col,transform=fig.transFigure))
    text(x+.012,.627,name,10.5,col)
ax=fig.add_axes([.658,.247,.239,.338])
ax.set(xlim=(-2.,2.),ylim=(-.5,3.5))
ax.spines[:].set_visible(False)
ax.set_xticks([-2,-1,0,1,2],["−2","−1","0","+1","+2"])
ax.set_yticks([])
ax.tick_params(axis="x",length=0,pad=6)
ax.grid(axis="x",color=hair,lw=.8)
ax.axvline(0,color=grey,lw=1.2)
def top(y):
    return .247+.338*(y+.5)/4.
for i,(m,label) in enumerate((("N","无 GT 仲裁"),("O","只用 GT 裁决"),("S","历史和探测有 GT"),("G","拟合也加入 GT"))):
    text(.516,top(3-i),label,11,ink,m=="N")
    for c,color,marker in ((0,teal,"o"),(1,clay,"D")):
        a=d[str(c)][m]["fresh"]["over"]["base"]
        v=a["mean"]
        yp=3-i+.165-.33*c
        ax.plot(a["ci"],[yp,yp],color=color,lw=1.9,solid_capstyle="round")
        ax.scatter(v,yp,marker=marker,c=color,s=40,edgecolor="white",lw=.7,zorder=5)
        text(.962,top(yp),f"{v:+.2f}".replace("-","−"),10.6,color,ha="right")
text(.035,.102,"* 前缀单票只做事后判断质量核查。112 次冲突来自 26 个不同位置，仲裁通过的 27 次只涉及其中 7 个位置。",10.3,grey)
text(.035,.052,"右图对比同监督普通学习。两组共用同一批新题，每段先合并 64 种顺序再按操作等权。只用 GT 裁决时保留原纠错目标，只决定接纳或拒绝。",10.3,grey)
fig.savefig(HERE/"effects.png",dpi=115,facecolor="white")
plt.close(fig)
