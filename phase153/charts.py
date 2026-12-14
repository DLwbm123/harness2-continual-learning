"""Make publication figures from the anonymous summaries."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent
PUB=HERE/'recorded'
fonts={f.name for f in font_manager.fontManager.ttflist}
face=next((f for f in ('PingFang SC','Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei') if f in fonts),'sans-serif')
ink,dim,grid='#112E45','#52687B','#DDE6EC'
coral,blue,green,purple='#C04D36','#2659A0','#008371','#744994'
plt.rcParams.update({'font.family':[face,'DejaVu Sans'],'text.color':ink,'axes.unicode_minus':False,
                     'xtick.color':dim,'ytick.color':dim,'font.size':11})


def read(name):
    return json.loads((PUB/(name+'.json')).read_text())


def text(f,x,y,label,size=11,color=ink,bold=False,ha='left'):
    f.text(x,y,label,fontsize=size,ha=ha,va='center',color=color,
           fontweight='bold' if bold else 'normal')


def line(f,y):
    f.add_artist(Line2D([.047,.953],[y,y],transform=f.transFigure,color=grid,lw=1))


def clean(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis='both',length=0,pad=6)


def save(fig,name):
    fig.savefig(HERE/f'{name}.png',dpi=136,metadata={'Software':'Matplotlib'},facecolor='white')
    plt.close(fig)


def adaptation():
    data=read('steps')
    f=plt.figure(figsize=(11.2,5.75))
    text(f,.046,.922,'原始步幅配合弱目标，第二步起误报增加，整段正确率下降',18,ink,True)
    text(f,.047,.846,'16 个首任务起点  ·  448 段留出对话  ·  只改变监督信号和学习率',11,dim)
    line(f,.79)
    arms=[('weak_standard','弱目标  0.002',coral,'o'),('weak_smaller','弱目标  0.0005',green,'o'),
          ('gt_standard','真实事件  0.002',blue,'s'),('gt_smaller','真实事件  0.0005',purple,'s')]
    for i,(k,s,col,mark) in enumerate(arms):
        text(f,.049+i*.231,.725,s,11,col,True)
    for side,(k,title,yt) in enumerate([('accuracy','整段正确率  %',[20,30,40,50,60,70]),
                                        ('false_positive','未给值字段的误报率  %',[0,10,20,30,40,50,60])]):
        x=.082+side*.464
        text(f,x-.035,.615,title,11.6,ink,True)
        ax=f.add_axes([x,.193,.385,.363])
        clean(ax)
        ax.set_xlim(-.05,3.55)
        ax.set_ylim(yt[0]-2,yt[-1]+2)
        ax.set_yticks(yt)
        ax.set_xticks(np.arange(4),['更新前','第 1 步','第 2 步','第 3 步'])
        ax.grid(axis='y',lw=.8,color=grid)
        for i,(name,_,col,sym) in enumerate(arms):
            y=data[name]['both'][k]
            ax.plot(np.arange(4),y,marker=sym,color=col,lw=2 if i<2 else 1.6,
                    ms=6,markeredgecolor='white',ls='-' if i<2 else '--',zorder=5-i)
            if i==0:
                ax.text(3.09,y[-1],f'{y[-1]:.1f}',color=col,fontsize=11,va='center',fontweight='bold')
    line(f,.098)
    text(f,.047,.048,'整段正确率按操作等权。误报率按全部真实未给值位置计算。每条曲线均自同一冻结模型开始。',10,dim)
    save(f,'adaptation')


def effects():
    middle=read('middle')
    extra=read('support')
    confirm=read('confirmation')
    items=[
        (confirm,'D-M','同幅筛选 − 首方向','552 段'),
        (confirm,'D-U','同幅筛选 − 随机','552 段'),
        (middle,'K24-U24','第 24 层延迟选择 − 普通','552 段'),
        (middle,'K48-U48','第 48 层延迟选择 − 普通','552 段'),
        (extra,'T-I','区间直接教学 − 普通','672 段'),
        (extra,'S-P','谱加权 − 同秩普通','672 段'),
        (extra,'G-P','谱加权复核 − 同秩普通','672 段'),
        (extra,'G-Q','谱加权复核 − 单系数','672 段')]
    f=plt.figure(figsize=(12.4,7.45))
    text(f,.047,.94,'撤掉经验后，哪种更新能改善新旧任务？',19,ink,True)
    text(f,.047,.874,'每行在相同训练目标下比较，左侧方法减去对照，单位为百分点。横线为按操作配对重抽的 95% 区间。',11,dim)
    line(f,.82)
    text(f,.047,.76,'比较',12,ink,True)
    text(f,.26,.76,'新题',12,ink,True)
    for j,(metric,label) in enumerate([('fresh','新操作整段正确率'),('endpoint','旧八项终点正确率')]):
        left=.345+.325*j
        text(f,left,.76,label,12,ink,True)
        maxval=max(abs(v) for r,k,*_ in items for a in r[metric]['diff'][k][:2] for v in a['ci'])
        lim=max(1,np.ceil(maxval*2)/2)
        ax=f.add_axes([left,.196,.235,.518])
        clean(ax)
        ax.set_yticks([])
        ax.set_ylim(-.5,len(items)-.5)
        ax.set_xlim(-lim*1.03,lim*1.03)
        ax.set_xticks([-lim,0,lim])
        ax.axvline(0,color=dim,lw=.9,zorder=-1)
        for sign in (-1,1):
            ax.axvline(sign*lim,color=grid,lw=.8,zorder=-1)
        for i,(r,k,name,n) in enumerate(items):
            y=len(items)-1-i
            fy=.196+.518*(y+.5)/len(items)
            if j==0:
                text(f,.047,fy,name,10.4,ink,i==6)
                text(f,.26,fy,n,10,dim)
            for c,col in enumerate([green,blue]):
                v=r[metric]['diff'][k][c]
                ym=y+(.145 if not c else -.145)
                ax.plot(v['ci'],[ym,ym],color=col,lw=1.6)
                ax.scatter([v['mean']],[ym],s=31,color=col,ec='white',lw=.7,zorder=3)
                label='0.00' if abs(v['mean'])<.005 else f"{v['mean']:+.2f}"
                text(f,left+.288,.196+.518*(ym+.5)/len(items),label,9,col,False,'right')
    line(f,.121)
    text(f,.047,.075,'●  主组',11,green,True)
    text(f,.141,.075,'●  复核组',11,blue,True)
    text(f,.258,.075,'552 段与 672 段为两次独立选段。相同操作类型可能重复，每次选段的两组共用新题。',10,dim)
    save(f,'effects')


def interaction():
    x=read('cross')['primary']
    f=plt.figure(figsize=(10.5,5.15))
    text(f,.05,.91,'训练目标改变后，经验对新任务的影响反转',18,ink,True)
    text(f,.05,.817,'谱加权并复核，减去同秩无经验对照。点表示两组平均变化，单位为百分点。',11,dim)
    line(f,.753)
    text(f,.05,.68,'普通训练目标',11,ink,True)
    for j,(metric,label,col) in enumerate([('fresh','新任务  ·  640 段',blue),('endpoint','旧任务终点  ·  448 段',green)]):
        left=.255+.36*j
        text(f,left,.68,label,11.5,ink,True)
        ax=f.add_axes([left,.284,.255,.31])
        clean(ax)
        ax.set_xlim(-.57,1.05)
        ax.set_ylim(-.52,1.52)
        ax.set_yticks([])
        ax.set_xticks([-.5,0,.5,1],['−0.5','0','+0.5','+1.0'])
        ax.grid(axis='x',color=grid,lw=.8)
        ax.axvline(0,color=dim,lw=1)
        for i,(name,title) in enumerate([('original','原弱目标'),('interval','区间目标')]):
            t=x[name][metric]
            value=t['average'][7]-t['average'][2]
            y=1-i
            fy=.284+.31*(y+.52)/2.04
            if j==0:
                text(f,.05,fy,title,12,ink,True)
            ax.plot([0,value],[y,y],color=col,lw=2.4,solid_capstyle='round')
            ax.scatter([value],[y],s=74,ec='white',color=col,zorder=3)
            text(f,left+.32,fy,f'{value:+.3f}',11,col,True,'right')
    line(f,.164)
    text(f,.05,.098,'同一批新题、相同的经验加权和复核方法。原弱目标下，1,380 次原始判断翻转中有 1,377 次从是变否。',10,dim)
    save(f,'interaction')


if __name__=='__main__':
    adaptation()
    if (PUB/'support.json').exists():
        effects()
    if (PUB/'cross.json').exists():
        interaction()
