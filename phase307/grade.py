"""Offline evaluator. Never imported by generation. Export only anonymous diagnostics."""
import gzip, json, subprocess
from pathlib import Path
from evobench.runner import Dataset, stable_order
from evobench.execution.trajectory import replay_trajectory
from evobench.evaluation.report import build_evaluation_report

H=Path(__file__).resolve().parent
O=H/'output'
R=H/'record'
KEYS=['A','B','C1','D1','E1','C2','D2','E2']

def read(f):
    b=f.read_bytes()
    return json.loads(gzip.decompress(b) if f.suffix=='.gz' else b)

def resources():
    statuses=[int((H/f'exit{i+1}').read_text()) for i in range(len(list(H.glob('pid*'))))]
    assert len(statuses)>=2 and statuses[-1]==0
    t0=int((H/'origin').read_text())
    duration=(H/f'exit{len(statuses)}').stat().st_mtime-t0
    size=int(subprocess.check_output(['du','-s','-B1',str(H)]).split()[0])
    peak=max([size]+[json.loads(s)['bytes'] for s in (H/'increment.jsonl').read_text().splitlines()])
    root=max(json.loads(s)['delta'] for s in (H/'storage.jsonl').read_text().splitlines())
    assert read(H/'budget.json')['device']=='7' and 0<duration<10800
    assert max(root,peak)<50_000_000_000 and int((H/'deadline').read_text())-t0==10800
    return dict(exits=statuses,elapsed=duration,directory_peak=peak,root_peak=root,gpu=7)

def grade():
    usage=resources()
    assert read(O/'done0.json')['n']==45
    lock=read(O/'locked.json')
    assert (O/'locked.json').stat().st_mtime<=min(p.stat().st_mtime for p in R.glob('test-*.json.gz'))
    ds=Dataset(H/'input')
    cohort=read(H/'cohort.json')
    assert sorted(t['family'] for t in cohort)==ds.family_ids()
    data=[]
    ids=set()
    for k,c in enumerate(cohort):
        fid=c['family']
        tools=ds.tools(fid)
        train=stable_order(ds.instances(fid,'acquisition'),fid,11)
        tests=stable_order(ds.instances(fid,'test'),fid,11)
        assert len(tests)==5 and len(train)>=12
        for x in train+tests:
            assert x['instance_id'] not in ids
            ids.add(x['instance_id'])
        for j,x in enumerate(train[:12]):
            if j<4:
                rs=[read(R/f'source-{j}.json.gz')['episodes'][k]]
            else:
                part='fit' if j<8 else 'val'
                rs=read(R/f'{part}-{k}-{j}.json.gz')
                if part=='val':
                    rs+=list(read(R/f'patch-val-{k}-{j}.json.gz')['arms'].values())
            assert all(e['trajectory']['instance_id']==x['instance_id'] for e in rs)
        by={key:[] for key in KEYS}
        for j,x in enumerate(tests):
            p=read(R/f'patch-test-{k}-{j}.json.gz')
            ab=read(R/f'test-{k}-{j}.json.gz')
            assert set(p['arms'])==set(KEYS)
            row=dict(k=k,j=j,meta=p['meta'],scores={},scan=[])
            row['scan_different_actions']=ab[0]['trajectory']['events']!=ab[1]['trajectory']['events']
            if p['meta']['hit']:
                turn=p['meta']['turn']
                row['tool_turn']=any('<tool_call>' in [
                    m['content'] for m in r['visible'] if m['role']=='assistant'][turn] for r in ab)
            else:
                row['tool_turn']=False
            for key,r in list(p['arms'].items())+list(zip(['scanA','scanB'],ab)):
                tr=r['trajectory']
                assert tr['instance_id']==x['instance_id'] and tr['split']=='test'
                grade=replay_trajectory(instance=x,tools=tools,trajectory=tr)
                assert not grade.get('agent_exception') and not grade['infrastructure_errors']
                assert grade['instance_id']==x['instance_id']
                assert grade['declared_complete']==(r['reason']=='answer')
                app=[a['atom_id'] for a in grade['atom_scores'] if a['applicable'] is True]
                ok=[a['atom_id'] for a in grade['atom_scores'] if a['applicable'] is True and a['correct'] is True]
                assert app and len(set(app))==len(app)
                if key.startswith('scan'):
                    row['scan'].append([len(ok),len(app)])
                    continue
                calls=sum(e['action_type']=='tool_call' for e in tr['events'])
                side='B' if key[0] in 'BC' else 'A'
                base=p['arms'][side]
                same=tr['events']==base['trajectory']['events']
                row['scores'][key]=[len(ok),len(app),calls,r['reason'],same]
                by[key].append(dict(instance_id=x['instance_id'],applicable_atom_ids=app,correct_atom_ids=ok))
            if p['meta']['hit']:
                stats=p['meta']['stats']
                for i in ['1','2']:
                    norm=stats['D'+i]['requested']
                    assert all(abs(stats[a+i]['requested']-norm)<1e-4*(1+norm) for a in 'CE')
            data.append(row)
        for a in KEYS:
            cell=dict(family_id=fid,source_id=ds.family(fid)['source_id'],checkpoint=100,
                      acquisition_count=4,reference_atoms=ds.reference_atoms(fid),
                      observed_reference_atom_ids=sorted({z for t in train[:4] for z in t['reference_atoms']}),
                      artifact_snapshot=dict(inspection_status='uninspectable',claims=[]),
                      tests=by[a],infrastructure_errors=[])
            off=build_evaluation_report([cell])['pooled']
            numbers=[row['scores'][a] for row in data if row['k']==k]
            assert abs(off['fsr']-sum(u[0]==u[1] for u in numbers)/len(numbers))<1e-8
            assert abs(off['amr']-sum(u[0] for u in numbers)/sum(u[1] for u in numbers))<1e-8
    assert len(data)==45
    return dict(lock=lock,resources=usage,first=read(O/'prepared.json'),second=read(O/'done0.json'),
                families=[r['family'] for r in cohort],data=data)

if __name__=='__main__':
    print(json.dumps(grade(),allow_nan=False))
