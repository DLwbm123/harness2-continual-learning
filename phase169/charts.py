"""Create the two local figures from aggregate public records, without training data."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
HERE=Path(__file__).resolve().parent
PUB=HERE/'recorded'
fonts={f.name for f in font_manager.fontManager.ttflist}
face=next((n for n in ('PingFang SC','Hiragino Sans GB','Source Han Sans CN','Noto Sans CJK SC',
                        'Microsoft YaHei','Arial Unicode MS') if n in fonts),'sans-serif')
ink,grey,line='#152E43','#536B7D','#D8E3EA'
colors=['#185BAD','#008274']
matplotlib.rcParams.update({'font.family':[face,'DejaVu Sans'],'text.color':ink,'font.size':12,
                            'axes.unicode_minus':False,'axes.labelcolor':grey,
                            'xtick.color':grey,'ytick.color':grey})
titles=['原弱目标','区间目标']
data=json.loads((PUB/'joint.json').read_text())
arms=data['arms']


def plot_contrasts():
    rows=[('S-P','前瞻选择与无教学'),('S-T','前瞻选择与即时选择'),
          ('S-F','前瞻选择与完整教学'),('F-Z','正常与中性教学'),('R-P','上下文估计与无教学'),
          ('H-P','扣除中性更新与无教学'),('H0-P','写入时校准与无教学'),('Hc-P','持续校准与无教学')]
    fig=plt.figure(figsize=(13.9,7.4),facecolor='white')
    fig.text(.035,.928,'再学两个操作后，新任务的整段正确率改变了多少？',fontsize=20,weight='bold')
    fig.text(.035,.873,'600 段互斥对话  /  11 项操作  /  两组各 64 条学习顺序  /  单位为百分点',fontsize=12,color=grey)
    maximum=max(abs(v) for record in data['settings'] for name,_ in rows
                for v in record['pairs'][name]['new'][2]['ci'])
    extent=max(.1,np.ceil(maximum*10)*.1)
    h=.625
    bottom=.156
    for i,(key,label) in enumerate(rows):
        y=bottom+h*(1.-(i+.5)/len(rows))
        if i%2==0:
            fig.add_artist(Rectangle((.026,y-h/(2*len(rows))),.947,h/len(rows),
                           transform=fig.transFigure,color='#F3F7FA',zorder=-2,lw=0))
        fig.text(.036,y,key,ha='left',va='center',fontsize=11.5,weight='bold')
        fig.text(.095,y,label,ha='left',va='center',fontsize=11.5)
    fig.text(.036,.802,'同一批新题上的配对差值',fontsize=12.5,weight='bold',color=grey)
    for k,record in enumerate(data['settings']):
        x=.296+.349*k
        ax=fig.add_axes([x,bottom,.25,h],facecolor='none')
        fig.text(x,.802,titles[k],fontsize=14,weight='bold',color=colors[k])
        fig.text(x+.314,.802,'差值',ha='right',fontsize=11,color=grey)
        ax.set_ylim(len(rows)-.5,-.5)
        ax.set_xlim(-extent*1.06,extent*1.06)
        ax.axvline(0,color='#92A7B6',lw=1.25)
        ax.set_xticks(np.linspace(-extent,extent,5))
        ax.set_xticklabels([f'{z:.2f}' if z else '0' for z in np.linspace(-extent,extent,5)])
        ax.set_yticks([])
        ax.tick_params(axis='x',length=0,labelsize=10,pad=8)
        ax.grid(axis='x',color=line,ls=':',lw=.8)
        for edge in ax.spines.values():
            edge.set_visible(False)
        for i,(name,_) in enumerate(rows):
            comp=record['pairs'][name]['new'][2]
            low,high=comp['ci']
            m=comp['mean']
            ax.hlines(i,low,high,color=colors[k],lw=2.4,zorder=3)
            ax.plot(m,i,marker='o',ms=8,mew=1.8,markeredgecolor=colors[k],
                    markerfacecolor='white' if low<=0<=high else colors[k],zorder=5)
            y=bottom+h*(1.-(i+.5)/len(rows))
            fig.text(x+.314,y,f'{m:+.3f}',va='center',ha='right',fontsize=12.0,color=colors[k],weight='bold')
    fig.text(.035,.047,'正值表示前一个方法更好。横线为按操作配对重抽的 95% 区间，空心点表示区间包含零。未校正多重比较。',color=grey,fontsize=11)
    fig.savefig(HERE/'confirmation.png',dpi=160)
    plt.close(fig)


def plot_path():
    keys=['S','T','R','H','F']
    labels=['前瞻选择','即时选择','上下文估计','扣除中性更新','完整教学']
    shades=['#174FA3','#CA5137','#008274','#6939A2','#778793']
    markers=['o','s','^','D','X']
    fig=plt.figure(figsize=(13.2,6.15),facecolor='white')
    fig.text(.044,.91,'经验撤掉后，收益能否随下一次学习保留下来？',fontsize=20,weight='bold')
    fig.text(.044,.847,'相对同秩无教学模型的新题整段正确率变化，单位为百分点。三个时点使用同一批 600 段对话。',color=grey)
    limits=[record['pairs'][k+'-P']['path'] for record in data['settings'] for k in keys]
    limits=np.array(limits)[:,:,0]
    low=min(0.,np.min(limits))
    high=max(0.,np.max(limits))
    pad=max(.05,.13*(high-low))
    for t,record in enumerate(data['settings']):
        l=.085+.475*t
        ax=fig.add_axes([l,.195,.377,.505])
        fig.text(l,.746,titles[t],color=colors[t],weight='bold',fontsize=15)
        ax.axhline(0,lw=1.2,c='#A8B8C0')
        ax.set_ylim(low-pad,high+pad)
        for edge in ax.spines.values():
            edge.set_visible(False)
        for i,key in enumerate(keys):
            y=np.array(record['pairs'][key+'-P']['path'])[:,0]
            ax.plot([0,1,2],y,marker=markers[i],mec='white',mew=.7,color=shades[i],ms=8,
                    lw=2.6 if i==0 else 2,linestyle='--' if i in (1,4) else '-',
                    label=labels[i],zorder=8-i)
        ax.set_xticks([0,1,2],['第六项写入后','再学一项','再学两项'])
        ax.set_xlim(-.18,2.18)
        ax.tick_params(length=0,pad=7,labelsize=11)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.grid(axis='y',ls=':',lw=.9,color=line)
    fig.legend(*ax.get_legend_handles_labels(),ncol=5,loc='lower center',bbox_to_anchor=(.5,.014),
               frameon=False,columnspacing=2.4,fontsize=11.5)
    fig.savefig(HERE/'durability.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    plot_contrasts()
    plot_path()
