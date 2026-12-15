"""Summarize the paired weak-target comparisons with a common scale and explicit old costs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager,ticker
from matplotlib.patches import Rectangle
import numpy as np

HERE=Path(__file__).resolve().parent
INK='#102E3A'
SOFT='#445D6A'
GRID='#D8E1E4'
PALETTE=('#006D66','#9B4619')
fonts={v.name for v in font_manager.fontManager.ttflist}
face=next((k for k in ('PingFang SC','Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei','PingFang HK') if k in fonts),'sans-serif')


def number(x):
    return f'{x:+.3f}'.replace('-','−') if abs(x)>=.0005 else '0.000'


def chart(data,items,title,subtitle,foot,target):
    plt.rcParams.update({'font.family':[face,'DejaVu Sans'],'text.color':INK,'axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                         'axes.spines.bottom':False,'xtick.color':SOFT})
    fig=plt.figure(figsize=(13.7,8.8),facecolor='#FFFFFF')
    fig.text(.036,.937,title,fontsize=21,weight='bold')
    fig.text(.036,.888,subtitle,fontsize=12,color=SOFT)
    for m,lab in enumerate(('原弱目标','区间目标')):
        fig.text(.785+.105*m,.939,'● '+lab,color=PALETTE[m],fontsize=12)
    y0,height=.152,.637
    left,width=.306,.33
    ax=fig.add_axes([left,y0,width,height])
    n=len(items)
    series=[q['pairs'] for q in data['settings']]
    cap=max(abs(y) for _,k in items for values in series for y in values[k]['new']['ci'])
    unit=next((a for a in (.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,1.,2.,5.,10.) if 3*a>=cap*1.025),max(cap/2,1.))
    ax.set_xlim(-3*unit,3*unit)
    ax.set_ylim(n,0)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(ticker.FixedLocator(np.linspace(-3*unit,3*unit,7)))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x,p:'0' if abs(x)<1.e-7 else f'{x:+.3g}'.replace('-','−')))
    ax.tick_params(length=0,labelsize=10,pad=6)
    ax.patch.set_alpha(0)
    ax.grid(axis='x',color=GRID,lw=.7)
    ax.axvline(0,color='#556A72',lw=1.15,zorder=1)
    for x,text in [(.036,'同一路径的比较'),(left+width/2,'新题变化及 95% 区间'),(.684,'新题'),(.761,'旧八项'),(.843,'来源项'),(.925,'净遗忘')]:
        fig.text(x,.81,text,color=SOFT,fontsize=11.8,ha='left' if x<.1 else 'center',weight='bold')
    for i,(label,key) in enumerate(items):
        if i%2==0:
            fig.add_artist(Rectangle((.026,y0+height*(n-i-1)/n),.942,height/n,
                                     transform=fig.transFigure,facecolor='#F2F6F6',edgecolor='none',zorder=-4))
        y=y0+height*(n-i-.5)/n
        fig.text(.036,y,label,fontsize=11.6,ha='left',va='center')
        fig.text(.284,y,key.replace('-','−'),ha='right',va='center',fontsize=10.2,color=SOFT,fontfamily='DejaVu Sans')
        for j,sgn in enumerate((-.176,.176)):
            d=series[j][key]
            r=d['new']
            lo,hi=r['ci']
            col=PALETTE[j]
            ax.hlines(i+.5+sgn,lo,hi,color=col,linewidth=2.2,zorder=2)
            ax.scatter([r['mean']],[i+.5+sgn],s=38,facecolor=col,edgecolor='white',linewidth=.6,zorder=3)
            for x,value in zip((.684,.761,.843,.925),[r['mean'],*d['old_vector'][:3]]):
                fig.text(x,y-sgn*height/n,number(value),fontsize=10.4,ha='center',va='center',
                         color=col,fontfamily='DejaVu Sans')
    fig.text(.036,.072,'单位为百分点。新题、旧八项和来源项越大越好，净遗忘越小越好。区间只反映按新操作配对重抽的波动。',color=SOFT,fontsize=10.9)
    fig.text(.036,.035,foot,color=SOFT,fontsize=10.6)
    fig.savefig(target,dpi=160,facecolor='white',metadata={'Software':'Matplotlib'})
    plt.close(fig)


if __name__=='__main__':
    values=json.loads((HERE/'recorded'/'confirmation.json').read_text())
    chart(values,[('通用合成与同秩普通学习','UT-P'),('通用合成与秩 4 普通学习','UT-O'),
        ('修复判别行的增量','UT-UH'),('通用合成与真实历史','UT-T'),
        ('提名时机与等量置换','UT-Mavg'),('扣除相同截距后','UTc-PUTc'),
        ('每条教一对与普通学习','AT-P'),('持续退化与随机字段','ET-AT')],
        '撤掉教学材料，再学两项后的迁移与保持',
        'SGD 官方测试分区的第二服务　·　20 项操作，960 段新对话　·　128 条训练路径，三种初始化',
        '旧八项共 448 段，沿用此前留出。Mavg 是两个同操作等量置换的平均。除前两行外均为机制诊断，未做多重校正。',HERE/'effects.png')
