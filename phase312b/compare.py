"""Compute paired development outcomes. Score one attempt per question, whatever the number of tokens."""
from collections import Counter
from pathlib import Path
import json
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'phase309'))
from analyze import check,rates,contrast
# Public aggregate counts only. See REPRODUCE.md. This does not score the official split.
NATIVE_WEIGHTS=(24,31,23,21,18,17)

def pct(n,d):return round(100*n/d,3) if d else None

def progress(old,key):
    """Recover exact counts for thirds-valued proxy returns from released sufficient statistics."""
    assert old['families'][1:4]==['pick_'+k+'_then_place_in_recep' for k in ('clean','heat','cool')]
    rows=[dict(zip(old['columns'],x,strict=True)) for x in old['arms'][key]['train']]
    result={}
    for f in [1,2,3]:
        table=[]
        for visit in [0,1]:
            start=18*visit+3*f
            group=rows[start:start+3]
            reach=sum(x['positive'] for x in group)
            end=sum(x['full'] for x in group)
            total=3*16*sum(x['avg'] for x in group)
            assert abs(total-round(total))<1e-5
            transformed=round(total)-reach-end
            assert 0<=end<=transformed<=reach<=48
            table.append([48,reach,transformed,end])
        result[old['families'][f]]=table
    pooled=[sum(x) for x in zip(*(row for block in result.values() for row in block),strict=True)]
    return dict(by_family_visit=result,enter_take_transform_finish=pooled,
                exits=[a-b for a,b in zip(pooled,pooled[1:])])

def compute(z,old):
    assert old['families']==z['families'] and len(z['tags'])==10 and z['tags'][0]=='success'
    bits={}
    table={}
    for key,cell in z['cells'].items():
        assert len(cell['stage'])==6 and all(len(x)==14 and x.isdigit() for x in cell['stage'])
        bits[key]=check([''.join('1' if ch=='0' else '0' for ch in row) for row in cell['stage']],14)
        counts=Counter(''.join(cell['stage']))
        sums={col:(max if col=='max_input' else sum)(r[i] for r in cell['totals']) for i,col in enumerate(z['columns'])}
        failed=dict(zip(z['columns'],cell['failed'],strict=True))
        frames=sums['steps']
        m=rates(bits[key])
        assert sums['win']==m['wins']==counts['0'] and m['n']==84
        summary=dict(stages={t:counts[str(i)] for i,t in enumerate(z['tags'])},
                     early_failure=cell['early_failure'],success_below_full=cell['success_below_full'],
                     mean_steps=round(frames/84,3),inputs=sums['inputs'],outputs=sums['outputs'],max_input=sums['max_input'],
                     prior_pair_repeat_pct=pct(sums['repeat'],frames),
                     failures_repeat_pct=pct(failed['repeat'],failed['steps']),
                     wrong_after_offer=counts['8'])
        if key[-1]=='G':
            summary.update(calls=sums['tries'],fallback=sums['fallback'],prefix_fixed=sums['prefix_fixed'])
            summary['fallback_step_pct']=pct(sums['fallback'],frames)
            summary['output_per_step']=round(sums['outputs']/frames,2)
            for event in ('any_fallback','any_prefix_fix'):
                flag=''.join(check(cell[event],14))
                cases=Counter(zip(flag,''.join(bits[key]),strict=True))
                assert cases['1','1']+cases['0','1']==m['wins']
                summary[event]=dict(affected=flag.count('1'),wins_with=cases['1','1'],
                                    wins_without=cases['0','1'],failed_with=cases['1','0'])
        else:
            summary.update(free_legal_pct=pct(sums['free_valid'],frames),
                           full_head_in_set_matches_pct=pct(sums['chosen_valid'],frames),
                           unforced_selected_pct=pct(sums['unforced_top'],frames),
                           menu_mass_pct=pct(sums['menu_mass'],frames),
                           label_changed=sums['label_perturbed'],label_checks=sums['label_checks'],
                           label_changed_pct=pct(sums['label_perturbed'],sums['label_checks']),
                           past_expired_pct=pct(sums['history_cuts'],frames),
                           partial_observation_pct=pct(sums['observation_cuts'],frames))
        if key[-1]=='O':
            prev=old['before'] if key[0]=='B' else old['arms']['D']
            summary.update(replay_held=contrast(bits[key],prev['transfer']),
                           replay_probe=contrast(cell['probe'],prev['retention']))
        summary['reweighted_dev_pct']=round(100*sum(q*n for q,n in zip(m['family'],NATIVE_WEIGHTS,strict=True))/(14*sum(NATIVE_WEIGHTS)),3)
        table[key]=dict(**m,**summary)
    pairs={}
    for a,b in [('BG','BO'),('DG','BG'),('DG','DO'),('BH','BO'),('DH','DO'),
                ('DO','BO'),('DH','BH'),('BG','BH'),('DG','DH')]:
        d=contrast(bits[a],bits[b])
        d['excl_family_pp']=[round((d['gained']-d['lost']-v)*100/70,3) for v in d['net_family']]
        pairs[a+'-'+b]=d
    # Same 84 paired problems. Keep four-way changes attached to their original family.
    w=[table['DG']['family'][i]-table['BG']['family'][i]-table['DO']['family'][i]+table['BO']['family'][i]
       for i in range(6)]
    audit={}
    for event in ['any_fallback','any_prefix_fix']:
        f1,f2=[''.join(z['cells'][k][event]) for k in ['BG','DG']]
        counts=Counter(zip(f1,f2,''.join(bits['BG']),''.join(bits['DG']),strict=True))
        audit[event]={}
        for x,y,label in [('0','0','neither'),('1','0','base_only'),('0','1','trained_only'),('1','1','both')]:
            audit[event][label]=dict(n=sum(v for (p,q,a,b),v in counts.items() if (p,q)==(x,y)),
                                    **{k:counts[(x,y,t[0],t[1])] for k,t in [('gained','01'),('lost','10'),('same_win','11'),('same_miss','00')]})
        assert sum(v['n'] for v in audit[event].values())==84
    return dict(cells=table,pairs=pairs,posthoc_events=audit,previous_training={key:progress(old,key) for key in ('A','D')},
                change_in_training_effect=dict(net_by_family=w,pp=round(100*sum(w)/84,2)))

if __name__=='__main__':
    raw=json.loads((root/'recorded/summary.json').read_text())
    old=json.loads((root.parent/'phase311/recorded/summary.json').read_text())
    print(json.dumps(compute(raw,old),indent=2))
