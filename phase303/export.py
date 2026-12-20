"""Read-only end-of-run checks and anonymous counts. No raw transcripts leave the runtime."""
from pathlib import Path
import sys,json,gzip,subprocess
from collections import Counter

def export(d):
    assert d.resolve().parent==Path.cwd()
    sys.path.insert(0,str(d))
    from cohort import SEEDS,ARMS
    from evobench.runner import Dataset,stable_order,checkpoint_values
    o=d/'output'
    r=d/'record'
    def read(f):
        b=f.read_bytes()
        return json.loads(gzip.decompress(b) if f.suffix=='.gz' else b)
    n=len(list(d.glob('pid*')))
    codes=[int((d/f'exit{j}').read_text()) for j in range(1,n+1)]
    assert n and codes[-1]==0
    info=read(o/'done0.json')
    assert (info['episodes'],info['cells'],info['tests'],info['training'])==(4284,540,2700,1584)
    def used(path):
        return int(subprocess.check_output(['du','-s','-B1',str(path)]).split()[0])
    size=used(d)
    elapsed=(d/f'exit{n}').stat().st_mtime-int((d/'origin').read_text())
    peak=max([size]+[json.loads(l)['bytes'] for l in (d/'increment.jsonl').read_text().splitlines()])
    # Only use samples recorded by the job, never inspect unrelated working directories.
    samples=[json.loads(l)['delta'] for l in (d/'storage.jsonl').read_text().splitlines()]
    delta=max(samples)
    assert int((d/'deadline').read_text())-int((d/'origin').read_text())<=72000
    assert max(peak,delta)<50_000_000_000 and 0<elapsed<72000
    assert read(d/'budget.json')['device']=='4'
    info.update(exits=codes,seconds=elapsed,final_bytes=size,sampled_max_bytes=peak,sampled_max_root_delta=delta,device=4)
    cohort=read(d/'cohort.json')
    assert len(cohort)==len({r['family'] for r in cohort})==9
    assert SEEDS==[11,23,37] and ARMS==['base','retrieval','reasoningbank','ace']
    assert len(list(o.glob('??-???-?-*.json')))==540 and len(list(o.glob('learn-*.json')))==1584
    ds=Dataset(d/'input')
    assert sorted(x['family'] for x in cohort)==ds.family_ids()
    cells=[]
    training=[]
    checks=Counter()
    def confirm(f,item):
        w=read(f)
        score=w['score']
        assert score['instance_id']==w['trajectory']['instance_id']==item['instance_id']
        assert item['split']==w['trajectory']['split'] and not score.get('infrastructure_errors')
        assert score['declared_complete']==(w['reason']=='answer')
        app={a['atom_id'] for a in score['atom_scores'] if a['applicable'] is True}
        yes={a['atom_id'] for a in score['atom_scores'] if a['applicable'] is True and a['correct'] is True}
        assert app and not score.get('agent_exception')
        num=sum(e['action_type']=='tool_call' for e in w['trajectory']['events'])
        checks[item['split']]+=1
        return len(yes),len(app),w['reason'],num
    for k,f in enumerate(cohort):
        key=f['family']
        canonical={x['instance_id']:i for i,x in enumerate(stable_order(ds.instances(key,'test'),key,0))}
        assert len(canonical)==5
        for seed in SEEDS:
            train,tests=[stable_order(ds.instances(key,s),key,seed) for s in ['acquisition','test']]
            assert len({i['instance_id'] for i in train+tests})==len(train)+len(tests)
            for arm in ARMS:
                stats=Counter()
                for i,item in enumerate(train,1):
                    tag=f'learn-{seed}-{k}-{arm}-{i:02d}'
                    a,b,reason,calls=confirm(r/(tag+'.json.gz'),item)
                    row=read(o/(tag+'.json'))
                    assert (row['solved'],row['stop'],row['calls'])==(a==b,reason,calls)
                    stats.update(row['tags'])
                    if arm in ('reasoningbank','ace'):
                        assert type(row['self_success']) is bool
                        stats['self_positive_and_solved']+=int(row['self_success'] and a==b)
                    else:
                        assert row['self_success'] is None
                    stats.update(dict(episodes=1,solved=int(a==b),calls=calls,added=row['added'],
                                      lessons=row['lessons'],positive_self_assessment=int(row['self_success'] is True)))
                    stats['stop_'+reason]+=1
                training.append(dict(seed=seed,family=key,arm=arm,stats=dict(stats)))
                for pct,seen in checkpoint_values(len(train),'five'):
                    tag=f'{seed}-{pct:03d}-{k}-{arm}'
                    cell=read(o/(tag+'.json'))
                    assert (cell['family'],cell['seed'],cell['arm'],cell['checkpoint'],cell['n'],cell['level'])==(
                        key,seed,arm,pct,seen,f['level'])
                    for j,item in enumerate(tests):
                        c=canonical[item['instance_id']]
                        assert confirm(r/f'{tag}-{j}.json.gz',item)==tuple(
                           cell[t][c] for t in ['correct','applicable','stop','calls'])
                    official=read(r/(tag+'-report.json.gz'))['pooled']
                    assert all(abs(official[t]-cell[u])<1e-8 for t,u in [('fsr','fsr'),('amr','pooled')])
                    checks['reports']+=1
                    cells.append(cell)
    assert checks==dict(acquisition=1584,test=2700,reports=540)
    return dict(resources=info,checked=dict(checks),families=cohort,cells=cells,training=training)

if __name__=='__main__':
    print(json.dumps(export(Path(sys.argv[1]).resolve()),allow_nan=False))
