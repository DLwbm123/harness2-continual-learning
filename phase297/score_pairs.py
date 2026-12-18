"""Recompute all contrasts on identical retail IDs. CPU-only, no private input."""
import json
from pathlib import Path
from collections import Counter
import sys
HERE=Path(__file__).resolve().parent
REF=HERE.parent/'phase293'/'recorded'
sys.path.insert(0,str(REF.parent))
from score import paired, summarize


def load(f):
    return json.loads(f.read_text())


def explain_openings(group,seed,rows,free):
    """Descriptive check, not conditioning the primary outcome or choosing a winner."""
    raw={'ours':free}
    for name,state in [('vanilla','vanilla'),('cpe','protected')]:
        raw[name]=load(REF/(state+'-'+group+'.json'))['rows']
    out={}
    for name,natural in raw.items():
        parts={}
        for s,f,r in zip(seed,natural,rows[name],strict=True):
            assert s['id']==f['id']==r['id']
            active=bool(s['calls'].get('agent_response'))
            other=bool(f['calls'].get('agent_response'))
            assert active==bool(r['calls'].get('agent_response'))
            which={(False,False):'neither',(True,False):'fixed_only',
                   (False,True):'natural_only',(True,True):'both'}[active,other]
            parts.setdefault(which,Counter()).update(n=1,natural=int(f['ok']),fixed=int(r['ok']),
                                                     gain=int(f['ok']<r['ok']),loss=int(f['ok']>r['ok']))
        out[name]=parts
    return out


def table(directory,group,common,allow_pending=False):
    stage='joint' if common else 'natural'
    path=directory/(stage+'-'+group+'.json')
    eligible=load(REF/'allocation.json')[group]
    ids=eligible['eval']
    if allow_pending and not path.exists():
        return {}
    source=REF/'paired' if common else REF
    seed=load(REF/('seed-'+group+'.json'))['rows']
    observed=load(path)
    new=observed['rows']
    natural=load(directory/('natural-'+group+'.json'))['rows']
    rows=dict(seed=seed,vanilla=load(source/('vanilla-'+group+'.json'))['rows'],
              cpe=load(source/('protected-'+group+'.json'))['rows'],ours=new)
    routes=observed['route']
    assert set(routes)==set(ids)
    if common:
        fast=directory/('fast-'+group+'.json')
        if fast.is_file() or not allow_pending:
            stripped=load(fast)
            rows['fast']=stripped['rows']
            assert set(stripped['route'])==set(ids)
            for a,b in zip(seed,rows['fast'],strict=True):
                key=b['id']
                mode=stripped['route'][key]
                if mode=='early':
                    assert b==a and not a['calls'].get('agent_response')
                elif mode=='replay':
                    assert a['calls'].get('agent_response') and b['calls'].get('agent_response')
                else:
                    label={'protected':'cpe','seed':'seed','vanilla':'vanilla','joint':'ours'}[mode]
                    assert b==rows[label][ids.index(key)]
    for name,items in rows.items():
        assert [r['id'] for r in items]==ids
        assert len(set(ids))==len(items)
        for r in items:
            assert r['ok']==int(r['db']==1 and r['nl']!=0)
    for a,b,c in zip(seed,new,natural,strict=True):
        how=routes[a['id']]
        if not common:
            assert how=='natural' and b==c
        elif how=='early':
            assert not a['calls'].get('agent_response') and b==a and a['end']=='user_stop'
        elif how=='exact':
            assert b==c and a['calls'].get('agent_response')
        else:
            assert how=='replay' and a['calls'].get('agent_response') and b['calls'].get('agent_response')
    test=set(eligible['test'])
    slices=dict(all=ids,official_test=eligible['test'],
                rest=[i for i in ids if i not in test],
                seed_active=[a['id'] for a in seed if a['calls'].get('agent_response')])
    output={'routes':dict(Counter(routes.values()))}
    if common:
        output['opening_opportunity']=explain_openings(group,seed,rows,natural)
    for subset,keep in slices.items():
        use={k:[a for a in v if a['id'] in keep] for k,v in rows.items()}
        assert len(use['ours'])==len(keep)
        scores={label:summarize(r) for label,r in use.items()}
        contrasts={f'ours_minus_{label}':paired(r,use['ours']) for label,r in use.items() if label!='ours'}
        for label,r in use.items():
            if label!='seed':
                contrasts[f'{label}_minus_seed']=paired(use['seed'],r)
        output[subset]=dict(scores=scores,contrasts=contrasts)
    return output


def compute(directory=HERE/'recorded',partial=False):
    result={}
    for common in [True,False]:
        scenario='fixed' if common else 'natural'
        result[scenario]={}
        for key in ['simple','complex']:
            z=table(directory,key,common,partial)
            if z:
                result[scenario][key]=z
                for tag in ['all','official_test']:
                    ss=z[tag]['scores']
                    print(scenario,key,tag,ss['seed']['n'],{k:v['correct'] for k,v in ss.items()})
    if not partial:
        for scenario,data in result.items():
            for subset in ['all','official_test']:
                a,b=[data[key][subset]['scores'] for key in ('simple','complex')]
                data['joint_improvement_'+subset]=bool(
                    all(b['ours']['correct']>b[t]['correct'] for t in ('seed','vanilla','cpe'))
                    and a['ours']['correct']>=a['seed']['correct']
                    and all(a['ours']['correct']>a[t]['correct'] for t in ('vanilla','cpe')))
    return result


if __name__=='__main__':
    summary=compute()
    (HERE/'recorded/summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
