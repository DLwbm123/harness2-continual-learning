"""Offline only. Export anonymous paired counts after all trajectories are sealed."""
from pathlib import Path
import gzip,json,subprocess
from evobench.runner import Dataset,stable_order
from evobench.execution.trajectory import replay_trajectory
from evobench.evaluation.report import build_evaluation_report

H=Path(__file__).resolve().parent
O,R=H/'output',H/'record'
KEYS=['A','D','R1','R2','R3','R4','R5']

def read(f):
    b=f.read_bytes()
    return json.loads(gzip.decompress(b) if f.suffix=='.gz' else b)

def resources():
    codes=[int((H/f'exit{i+1}').read_text()) for i in range(len(list(H.glob('pid*'))))]
    assert codes and codes[-1]==0
    start=int((H/'origin').read_text())
    spent=(H/f'exit{len(codes)}').stat().st_mtime-start
    size=int(subprocess.check_output(['du','-s','-B1',str(H)]).split()[0])
    peak=max([size]+[json.loads(s)['bytes'] for s in (H/'increment.jsonl').read_text().splitlines()])
    root=max(json.loads(s)['delta'] for s in (H/'storage.jsonl').read_text().splitlines())
    assert read(H/'budget.json')['device']=='7' and 0<spent<10800
    assert max(root,peak)<50_000_000_000 and int((H/'deadline').read_text())-start==10800
    return dict(exits=codes,elapsed=spent,directory_peak=peak,root_peak=root,gpu=7)

def actions(z):
    return [e['tool_call'] for e in z['trajectory']['events'] if e['action_type']=='tool_call']

def different(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)) if len(a)!=len(b) else None)

def export():
    usage=resources()
    done=read(O/'done0.json')
    assert done['n']==45 and list(done['arms'])==KEYS
    lock=read(O/'locked.json')
    files=list(R.glob('episodes-*.json.gz'))
    assert len(files)==45 and min(f.stat().st_mtime for f in files)>=(O/'locked.json').stat().st_mtime
    ds=Dataset(H/'input')
    cohort=read(H/'cohort.json')
    assert sorted(t['family'] for t in cohort)==ds.family_ids()
    rows=[]
    seen=set()
    for k,c in enumerate(cohort):
        fam=c['family']
        train=stable_order(ds.instances(fam,'acquisition'),fam,11)
        tests=stable_order(ds.instances(fam,'test'),fam,11)
        tools=ds.tools(fam)
        assert len(tests)==5 and len(train)>=12
        for x in train+tests:
            assert x['instance_id'] not in seen
            seen.add(x['instance_id'])
        by={a:[] for a in KEYS}
        for j,x in enumerate(tests):
            y=read(R/f'episodes-{k}-{j}.json.gz')
            assert set(y)==set(KEYS)
            row=dict(k=k,j=j,scores={})
            for a in KEYS:
                r=y[a]
                tr=r['trajectory']
                assert tr['split']=='test' and tr['instance_id']==x['instance_id']
                assert r['times']==sorted(set(r['times'])) and len(r['ids'])<=18
                assert all(0<=i<len(r['ids']) for i in r['times'])
                assert all(0<len(ids)<=256 for ids in r['ids'])
                calls=actions(r)
                assert len(calls)<=18
                assert len(r['energy'])==3
                assert (a!='A' and r['times']) or (not r['writes'] and not sum(sum(z) for z in r['energy']))
                assert 0<=r['writes']<=12*len(r['times'])
                g=replay_trajectory(instance=x,tools=tools,trajectory=tr)
                assert not g['infrastructure_errors'] and not g.get('agent_exception')
                assert g['instance_id']==x['instance_id'] and g['declared_complete']==(r['reason']=='answer')
                rowscore=[v for v in g['atom_scores'] if v['applicable'] is True]
                app=[s['atom_id'] for s in rowscore]
                ok=[s['atom_id'] for s in rowscore if s['correct'] is True]
                assert app and len(set(app))==len(app)
                same=calls==actions(y['A'])
                same_tools=[z['tool_id'] for z in calls]==[z['tool_id'] for z in actions(y['A'])]
                same_d=calls==actions(y['D'])
                first=different(r['ids'],y['A']['ids'])
                row['scores'][a]=dict(correct=len(ok),total=len(app),calls=len(calls),stop=r['reason'],
                     points=len(r['times']),writes=r['writes'],energy=r['energy'],same_A=same,same_D=same_d,
                     same_tool_order_A=same_tools,
                     first_change=first,change_on_patched_turn=(first in r['times'] if first is not None else False))
                by[a].append(dict(instance_id=x['instance_id'],applicable_atom_ids=app,correct_atom_ids=ok))
            rows.append(row)
        for a in KEYS:
            cell=dict(family_id=fam,source_id=ds.family(fam)['source_id'],checkpoint=100,acquisition_count=4,
                      reference_atoms=ds.reference_atoms(fam),
                      observed_reference_atom_ids=sorted({z for i in train[:4] for z in i['reference_atoms']}),
                      artifact_snapshot=dict(inspection_status='uninspectable',claims=[]),
                      tests=by[a],infrastructure_errors=[])
            m=build_evaluation_report([cell])['pooled']
            z=[r['scores'][a] for r in rows if r['k']==k]
            assert abs(m['fsr']-sum(t['correct']==t['total'] for t in z)/5)<1e-8
            assert abs(m['amr']-sum(t['correct'] for t in z)/sum(t['total'] for t in z))<1e-8
    return dict(resources=usage,lock=lock,meters=done['meters'],families=[c['family'] for c in cohort],data=rows)

if __name__=='__main__':
    print(json.dumps(export(),allow_nan=False))
