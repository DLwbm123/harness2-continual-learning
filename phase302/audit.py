"""Post-run validation and a separate termination-sensitivity diagnostic. No model inference."""
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys

def counts(score):
    assert not score.get('infrastructure_errors') and not score.get('agent_exception')
    app={a['atom_id'] for a in score['atom_scores'] if a['applicable'] is True}
    good={a['atom_id'] for a in score['atom_scores'] if a['applicable'] is True and a['correct'] is True}
    assert app
    return len(good),len(app)

def ending(t):
    s=t['visible'][-1]['content']
    if (t['reason']=='incomplete' and s.endswith('<tool_call>') and '<function=' not in s
            and s.count('<tool_call>')==1 and '</tool_call>' not in s):
        return 'dangling'
    return t['reason']

def calls(t):
    return [x['tool_call'] for x in t['trajectory']['events'] if x['action_type']=='tool_call']

def review(root):
    rec=root/'record'
    out=root/'output'
    assert (out/'done0.json').exists()
    sys.path.insert(0,str(root))
    from evobench.runner import Dataset,stable_order,checkpoint_values
    from evobench.execution.trajectory import replay_trajectory
    ds=Dataset(root/'input')
    family,=ds.family_ids()
    train,test=[ds.instances(family,s) for s in ('acquisition','test')]
    tools=ds.tools(family)
    assert len(train)==28 and len(test)==14
    canonical={x['instance_id']:j for j,x in enumerate(stable_order(test,family,0))}
    assert len(canonical)==14 and not set(canonical).intersection(x['instance_id'] for x in train)
    def read(name,item):
        t=json.loads(gzip.decompress((rec/(name+'.json.gz')).read_bytes()))
        assert t['trajectory']['instance_id']==item['instance_id']==t['score']['instance_id']
        assert t['trajectory']['split']==item['split']
        assert t['score']['declared_complete']==(t['reason']=='answer')
        return t
    ntrain=ntest=nreports=0
    summary=[]
    paired=[]
    learning=[]
    arms=('base','memory','joint')
    for seed in (11,23,37):
        train_order=stable_order(train,family,seed)
        tests=stable_order(test,family,seed)
        for arm in arms:
            hist=Counter()
            solved=0
            for i,item in enumerate(train_order,1):
                t=read(f'train-{seed}-{arm}-{i:02d}-0',item)
                hist[ending(t)]+=1
                a,b=counts(t['score'])
                solved+=a==b
                ntrain+=1
            learning.append(dict(seed=seed,arm=arm,endings=dict(hist),solved=solved))
        for pct,n in checkpoint_values(len(train),'five'):
            groups={}
            for arm in arms:
                tag=f'{seed}-{pct:03d}-{arm}'
                cell=json.loads((out/(tag+'.json')).read_text())
                report=json.loads(gzip.decompress((rec/(tag+'-report.json.gz')).read_bytes()))
                assert (cell['seed'],cell['arm'],cell['n'],cell['checkpoint'])==(seed,arm,n,pct)
                assert abs(cell['fsr']-report['pooled']['fsr'])<1e-8
                assert abs(cell['pooled']-report['pooled']['amr'])<1e-8
                nreports+=1
                hist=Counter()
                alt=[]
                patterns=set()
                groups[arm]=[]
                for j,item in enumerate(tests):
                    k=canonical[item['instance_id']]
                    t=read(f'{tag}-{j}',item)
                    a,b=counts(t['score'])
                    assert (a,b,int(a==b),len(calls(t)),t['reason'])==tuple(
                        cell[f][k] for f in ('correct','applicable','full','tools','stop'))
                    term=ending(t)
                    hist[term]+=1
                    groups[arm].append((calls(t),term,a))
                    patterns.add(json.dumps(calls(t),sort_keys=True))
                    # Only a sensitivity analysis. Never replace an original trajectory or score.
                    other=a
                    if term=='dangling' and pct==100:
                        tr=deepcopy(t['trajectory'])
                        assert tr['events'][-1]['action_type']=='termination'
                        tr['events'][-1]['termination']['declared_complete']=True
                        tr['status']='completed'
                        check=replay_trajectory(instance=item,tools=tools,trajectory=tr)
                        other,denom=counts(check)
                        assert denom==b
                    alt.append((other,b))
                    ntest+=1
                row=dict(seed=seed,n=n,arm=arm,endings=dict(hist),unique_call_sequences=len(patterns))
                if pct==100:
                    row['sensitivity_only']=dict(wins=sum(a==b for a,b in alt),
                        amr=sum(a/b for a,b in alt)/len(alt),pooled=sum(a for a,b in alt)/sum(b for a,b in alt))
                summary.append(row)
            pairs=list(zip(groups['memory'],groups['joint']))
            paired.append(dict(seed=seed,n=n,
                same_calls=sum(a[0]==b[0] for a,b in pairs),
                same_end=sum(a[1]==b[1] for a,b in pairs),
                different_score=sum(a[2]!=b[2] for a,b in pairs),
                different_score_same_calls_and_end=sum(
                    a[2]!=b[2] and a[:2]==b[:2] for a,b in pairs)))
    assert (ntrain,ntest,nreports)==(252,630,45)
    assert len(list(rec.glob('*.json.gz')))==ntrain+ntest+nreports
    return dict(training_episodes=ntrain,test_episodes=ntest,official_reports=nreports,
                unique_test_items=len(canonical),acquisition=learning,evaluations=summary,paired=paired)

if __name__=='__main__':
    print(json.dumps(review(Path(sys.argv[1])),allow_nan=False))
