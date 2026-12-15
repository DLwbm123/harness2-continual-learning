"""Recompute transfer, retention and conflict diagnostics from the blinded outcome files."""
import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
REC=HERE/'recorded'
sys.path.insert(0,str(HERE.parent/'phase210'))
from report import interval,phase,arrays,summary
from sensitivity import from_arrays
from confirmation_report import compare,primary_rule,pooled,short,retention

IDS=[238,240,242]
COMPARE=('D-P D-O D-UT D-B D-I D-L D-R D-S D7-B D-D7 D-D8 D8-B '
         'C-UT B-C B-UT D-C HD-T AD-AT D-HD D-AD UT-T UT-UH UT-UF T-H T-F F-Z UF-UZ').split()
FOCUS=('D-P D-O D-UT D-B D-I D-L D-R D-S D7-B D-D7 D-D8 D8-B UT-P AT-P HD-T AD-AT').split()


def diagnostics(blocks,t):
    result=[]
    active=blocks[0]['counts'][t,:,0]>0
    allrows=np.concatenate([x['checks'][t] for x in blocks])
    for h in range(2):
        stages={}
        for i,key in enumerate(['D','I','L','R','S','HD','AD']):
            subset=np.tile(active if key!='AD' else np.ones(128,bool),3)
            a=allrows[subset,h,i]
            change=a[:,4]>0
            stats=dict(paths=len(a),affected=int(change.sum()),active=int(a[:,0].sum()),
                       at_start=int(a[:,1].sum()),at_end=int(a[:,2].sum()),
                       persistent=int(a[:,3].sum()),selected=int(a[:,4].sum()),
                       rank=int(a[:,5].sum()),nontrivial=int((a[:,8]>1.e-8).sum()),
                       retained=(a[:,7]/np.maximum(a[:,6],1.e-24)).mean(),
                       relative_change=a[:,8].mean(),orthogonality_max=a[:,9].max(),
                       response_after=a[change,10].mean() if change.any() else None,
                       changed_signs=int(a[:,13].sum()))
            stages[key]=stats
        result.append(stages)
    return result


def run():
    blocks=[phase(n,REC) for n in IDS]
    ref=blocks[0]
    for d in blocks:
        for k in ('counts','arms','order','base'):
            assert np.array_equal(d[k],ref[k])
        assert d['transfer'].shape==(2,128,22,2,13,48)
        assert np.array_equal(d['order'][:64],d['order'][64:])
    output=dict(base=ref['base'].mean()*100,seeds=[350,351,352],jobs=IDS,settings=[])
    for t in (0,1):
        per_seed=[arrays(d,t) for d in blocks]
        scores=pooled(per_seed)
        unadapted=blocks[0]['base'].mean(-1)*100
        vs_initial={k:interval(v[0][:,-1,0].mean(0)-unadapted) for k,v in scores.items()}
        absolute={k:summary(scores,[(k,1)]) for k in scores}
        pairs={k:compare(scores,k) for k in dict.fromkeys([a+'-P' for a in scores if a!='P']+COMPARE)}
        mask=ref['counts'][t,:,0]>0
        assert mask.sum()==58
        assert np.allclose(pairs['D-UT']['checkpoints'][0],0)
        assert np.allclose(pairs['D-D7']['checkpoints'][:2],0)
        assert np.allclose(pairs['D8-B']['checkpoints'][:2],0)
        for k,v in pairs.items():
            assert np.isclose(v['old_vector'][2],v['old_vector'][3]-v['old_vector'][4])
        required=['D-P','D-O'] if t==0 else ['D-P']
        passed={k:primary_rule(pairs[k]) for k in FOCUS}
        output['settings'].append(dict(vs_initial=vs_initial,absolute=absolute,pairs=pairs,
                seeds=[{k:short(compare(s,k)) for k in FOCUS} for s in per_seed],
                eligible={k:compare(scores,k,mask) for k in FOCUS if k not in ('AT-P','AD-AT')},
                old_by_order={k:retention(blocks,t,scores,k) for k in FOCUS},
                sensitivity={k:from_arrays(ref['order'],scores,*k.split('-')) for k in FOCUS},
                diagnostics=diagnostics(blocks,t),passed=passed,
                main=all(all(passed[k]) for k in required),
                mechanism=all(all(passed[k]) for k in ['D-UT','D-B'])))
    output['joint_pass']=all(s['main'] for s in output['settings'])
    return output


if __name__=='__main__':
    d=run()
    (REC/'summary.json').write_text(json.dumps(d,default=lambda z:z.tolist(),allow_nan=False,
                                                 separators=(',',':'))+'\n')
    for t,q in enumerate(d['settings']):
        print(t,'main',q['main'],'mechanism',q['mechanism'])
        for k in FOCUS:
            v=q['pairs'][k]
            print(k,np.round([v['new']['mean'],*v['new']['ci'],v['alternate'],*v['old_vector'][:3]],4))
