"""Analyze completed runs of the same executor. Never pool repetitions as independent questions."""
from pathlib import Path
from collections import Counter
import sys
import json
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'phase309'))
from analyze import check,contrast,rates,family_interval

def calc(z,prev):
    for k in ('families','tags','columns'):assert z[k]==prev[k]
    assert z['tags'][0]=='success'
    previous={'B0':prev['cells']['BG'],'D0':prev['cells']['DG']}
    current={k[0]:v for k,v in z['cells'].items()}
    assert set(current) in ({'B','D'},{'B','D','A','T'})
    cells={**previous,**current}
    out={'scores':{},'pairs':{},'mean_effects':{},'fallback_pairs':{},'failure_pairs':{}}
    scores={}
    flags={}
    for k,c in cells.items():
        assert all(len(s)==14 and s.isdigit() for s in c['stage'])
        bits=check([''.join('1' if x=='0' else '0' for x in s) for s in c['stage']],14)
        scores[k]=bits
        flags[k]=''.join(check(c['any_fallback'],14))
        clean=Counter(zip(flags[k],''.join(bits),strict=True))
        m=rates(bits)
        agg={name:sum(r[i] for r in c['totals']) for i,name in enumerate(z['columns'])}
        assert agg['win']==m['wins'] and m['n']==84 and agg['steps']>=84
        m.update(steps=agg['steps'],mean_steps=round(agg['steps']/84,3),calls=agg['tries'],
                 inputs=agg['inputs'],outputs=agg['outputs'],fallback=agg['fallback'],
                 fallback_pct=round(100*agg['fallback']/agg['steps'],3),prefix_fixed=agg['prefix_fixed'],
                 affected=flags[k].count('1'),wins_unaffected=clean['0','1'],wins_affected=clean['1','1'],
                 repeated_pct=round(100*agg['repeat']/agg['steps'],3),seconds=c['seconds'])
        out['scores'][k]=m
    pairs=['B-B0','D-D0','D0-B0','D-B']
    if 'T' in cells:pairs+=['T-A','A-B','T-B','T-D','D-A']
    for name in pairs:
        a,b=name.split('-')
        r=contrast(scores[a],scores[b])
        net=r['net_family']
        r['excl_family_pp']=[round(100*(sum(net)-x)/70,3) for x in net]
        out['pairs'][name]=r
        joint=Counter(zip(flags[a],flags[b],''.join(scores[a]),''.join(scores[b]),strict=True))
        tables={}
        for both,x,y in [('neither','0','0'),('left_only','1','0'),('right_only','0','1'),('both','1','1')]:
            d={key:joint[(x,y,la,lb)] for key,la,lb in [('gained','1','0'),('lost','0','1'),
                                                       ('both_win','1','1'),('both_miss','0','0')]}
            tables[both]={**d,'n':sum(d.values())}
        assert sum(v['n'] for v in tables.values())==84
        for key in ('gained','lost'):assert r[key]==sum(v[key] for v in tables.values())
        out['fallback_pairs'][name]=tables
        # Diagnostic only. Label the failed side of a disagreement using the 312b stage code.
        sides={'gained':Counter(),'lost':Counter()}
        for i,j in zip(''.join(cells[a]['stage']),''.join(cells[b]['stage']),strict=True):
            if i=='0' and j!='0':sides['gained'][z['tags'][int(j)]]+=1
            if i!='0' and j=='0':sides['lost'][z['tags'][int(i)]]+=1
        assert all(sum(sides[k].values())==r[k] for k in sides)
        out['failure_pairs'][name]={k:dict(v) for k,v in sides.items()}
    for k in ('B','D'):
        sa,sb=out['scores'][k+'0'],out['scores'][k]
        out['mean_effects'][k+'_two_executions_pct']=round(100*(sa['wins']+sb['wins'])/(2*84),3)
    first=out['pairs']['D0-B0']['net_family']
    second=out['pairs']['D-B']['net_family']
    mean2=[a+b for a,b in zip(first,second,strict=True)]
    delta=[a-b for a,b in zip(second,first,strict=True)]
    out['mean_effects'].update(equal_weight_gain_pp=round(100*sum(mean2)/(2*84),3),
                              change_in_gain_pp=round(100*sum(delta)/84,3),
                              family_bootstrap_95_pp=family_interval(mean2,2*84),
                              net_family_per_execution=[x/2 for x in mean2])
    # Descriptive cross-tab added while the repeat was in flight. Does not select a model.
    labels=['loss','tie','gain']
    def per_task(a,b):
        return [labels[1+int(x)-int(y)] for x,y in zip(''.join(scores[a]),''.join(scores[b]),strict=True)]
    cases=Counter(zip(per_task('D0','B0'),per_task('D','B'),strict=True))
    table={i:{j:cases[(i,j)] for j in labels} for i in labels}
    for caption,key in [('loss','lost'),('gain','gained')]:
        assert sum(table[caption].values())==out['pairs']['D0-B0'][key]
        assert sum(row[caption] for row in table.values())==out['pairs']['D-B'][key]
    out['same_task_effects']=table
    return out

if __name__=='__main__':
    raw=json.loads((root/'recorded/summary.json').read_text())
    old=json.loads((root.parent/'phase312b/recorded/summary.json').read_text())
    print(json.dumps(calc(raw,old),indent=2))
