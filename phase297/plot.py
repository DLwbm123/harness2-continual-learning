"""Render paired end-of-stream scores. No raw trajectories or network are needed."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parent
CJK=('Hiragino Sans GB','Noto Sans CJK SC','Source Han Sans SC','Microsoft YaHei','WenQuanYi Zen Hei')


def plot(summary,target):
    available={p.name for p in fm.fontManager.ttflist}
    family=next((s for s in CJK if s in available),None)
    def tr(zh,en):
        return zh if family else en
    ink='#182f45'
    muted='#51687c'
    plt.rcParams.update({'font.family':['DejaVu Sans',family] if family else 'DejaVu Sans','text.color':ink})
    fig=plt.figure(figsize=(11.8,6.45),dpi=165,facecolor='white')
    ax=fig.add_axes([0,0,1,1])
    ax.set_xlim(0,1180)
    ax.set_ylim(645,0)
    ax.axis('off')

    def label(x,y,text,size=12,color=ink,bold=False):
        ax.text(x,y,text,va='center',fontsize=size,color=color,weight='bold' if bold else 'normal')

    label(42,43,tr('固定客户开场后，两类任务的得分都低于共同起点',
                   'With the opening fixed, both scores fall below the shared start'),19,ink,True)
    label(42,85,tr('τ²-Bench  零售   /   本地 30B     ·     横条为通过率，数字为答对题数和总题数，虚线为学完简单题的成绩',
                   'Retail   /   Local 30B     ·     Bars show success rates, labels show counts. Dashed lines mark the shared start.'),11,muted)
    sections=[('fixed',176,tr('固定开场   ·   主比较','Fixed opening   /   primary')),
              ('natural',434,tr('自然开场   ·   辅助比较','Natural opening   /   secondary'))]
    groups=[('simple',283,tr('简单题保持','Simple retention')),('complex',728,tr('复杂题留出','Complex holdout'))]
    names={'seed':tr('共同起点','Shared start'),'vanilla':'Vanilla','cpe':'CPE-style',
           'ours':tr('我们的完整方法','Our full method'),'fast':tr('只用新流程','Workflow only')}
    colors={'seed':'#526d86','vanilla':'#abb8c7','cpe':'#abb8c7','ours':'#087a74','fast':'#a97740'}
    maximum=max(50.,max(q['percent'] for key,_,_ in sections for group,_,_ in groups
                       for q in summary[key][group]['all']['scores'].values()))
    scale=255./maximum
    for stage,origin,title in sections:
        label(42,origin-43,title,11.7,ink,True)
        order=['seed','vanilla','cpe','ours']
        if 'fast' in summary[stage]['complex']['all']['scores']:
            order.append('fast')
        for i,name in enumerate(order):
            y=origin+i*40
            label(42,y,names[name],12,colors[name] if name in ('ours','fast') else ink,name=='ours')
        for field,left,headline in groups:
            data=summary[stage][field]['all']['scores']
            label(left,origin-43,headline,11.7,ink,True)
            for i,name in enumerate(order):
                q=data[name]
                y=origin+i*40
                w=q['percent']*scale
                ax.add_patch(Rectangle((left,y-8),w,16,fc=colors[name],ec='none'))
                label(left+271,y,f"{q['correct']}/{q['n']}   {q['percent']:.1f}%",11.1,
                      colors[name] if name in ('ours','fast') else ink,name=='ours')
            reference=left+data['seed']['percent']*scale
            ax.plot([reference,reference],[origin+11,origin+40*(len(order)-1)+16],color=ink,lw=.95,dashes=(2,2))
    for h in (151,365,410,589):
        ax.plot([42,1134],[h,h],lw=.8,color='#d4dfe5')
    label(42,616,tr('两种开场使用同一批题，不能合并计数。34 道简单题中有 12 道从未用于拟合或选轮。',
                    'Both conditions reuse the same requests. Only 12 of 34 simple requests were excluded from fitting and selection.'),10.6,muted)
    fig.savefig(target,dpi=165)
    plt.close(fig)


if __name__=='__main__':
    plot(json.loads((ROOT/'recorded/summary.json').read_text()),ROOT/'retail.png')
