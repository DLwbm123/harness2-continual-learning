"""Publish allowlisted scores and storage counters. The original 293 records stay unchanged."""
from pathlib import Path
import json
import sys
from score_pairs import compute, load, HERE, REF


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def export(d):
    rec=HERE/'recorded'
    rec.mkdir(exist_ok=True)
    def take(k):
        return load(d/(k+'.json'))
    assert all(take('done'+str(j))['complete'] for j in [0,1])
    fields=set('id ok db nl assertions end turns tools errors malformed calls retry'.split())
    for scenario in ('joint','natural','fast'):
        for group in ('simple','complex'):
            fname=scenario+'-'+group
            pack=take(fname)
            assert set(pack)=={'route','rows'}
            assert all(set(item)==fields and item['id'].isdecimal() for item in pack['rows'])
            assert all(set(a['calls'])<=set('agent_response user_simulator_response adviser nl_assertions_eval'.split()) for a in pack['rows'])
            save(rec/(fname+'.json'),pack)
    for key in ('learning','effects','isolation','fast','p-selected','done0','done1','trace_audit'):
        save(rec/(key+'.json'),take(key))
    data=take('learning')
    assert data['positions']==take('done0')['positions']
    assert sum(r['used'] for r in data['candidates'])==data['selected']
    assert sum(r['used'] for r in data['directions'])==data['accepted']
    assert all(z['R']>=0 and z['P']>1e-8 and z['energy']>0 for z in data['directions'] if z['used'])
    assert all(not z['used'] or z['eligible'] for z in data['directions'])
    assert (data['accepted']>0)==(data['old_delta_norm']>0)
    if data['parameters']:
        check=take('isolation')
        assert check['checked'] and check['changes']==1 and check['protected_calls']==4
    summary=compute(rec)
    save(rec/'summary.json',summary)
    direct=take('trace_audit')
    for group in ['simple','complex']:
        for axis in ('first_observed_difference','first_action_difference'):
            for name,records in direct[group][axis].items():
                other='cpe' if name=='protected' else name
                change=summary['fixed'][group]['all']['contrasts']['ours_minus_'+other]
                for f,g in [('total','n'),('gain','wrong_to_right'),('loss','right_to_wrong')]:
                    assert sum(a.get(f,0) for a in records.values())==change[g]
    details=take('telemetry')
    usage=take('usage')
    ceiling=int((d/'deadline').read_text())
    start=int((d/'start').read_text())
    goal=take('budget')
    final=details['attempts'][-1]
    assert final['exit']=='0' and final['last']<goal['deadline']<=ceiling
    assert ceiling-start<=79800 and start==details['started']
    base=int((d/'baseline').read_text())
    assert base==goal['series_baseline']
    def samples(k):
        return [json.loads(s) for s in (d/(k+'.jsonl')).read_text().splitlines() if s]
    delta=max(r['used']-base for r in samples('storage'))
    size=max([r['bytes'] for r in samples('increment')]+[details['size']])
    assert max(delta,size)<40_000_000_000
    save(rec/'resources.json',dict(physical_gpu=int(goal['device']),budget_start=start,deadline=ceiling,
        exits=[v['exit'] for v in details['attempts']],wall_seconds=int(final['last'])-start,
        peak_dir_with_final=size,peak_root_sampled_delta=delta,final_allocated=details['size'],
        observations=len(samples('storage')),episodes=take('episodes-summary'),model_usage=usage))


def snapshot(source, temp):
    """Collect aggregate counters after shutdown, keeping all conversations at source."""
    from collections import Counter, defaultdict
    from subprocess import check_output
    import time
    import shutil
    from trace_audit import analyze

    start=int((source/'start').read_text())
    runs=[]
    for log in sorted(source.glob('run*.log'),key=lambda p:int(p.stem[3:])):
        status=(source/('exit'+log.stem[3:])).read_text().strip()
        runs.append(dict(run=log.stem,exit=status,last=log.stat().st_mtime))
    assert runs and runs[-1]['exit']=='0'
    episodes=source/'record/episodes'
    usage=defaultdict(Counter)
    for line in (source/'record/usage.jsonl').read_text().splitlines():
        row=json.loads(line)
        usage[row['role']].update(dict(calls=1,input=row['n'],generated=row['m'],limit=int(row['stop']=='length')))
    size=int(check_output(['du','-s','-B1',str(source)]).split()[0])
    save(temp/'telemetry.json',dict(measured=int(time.time()),size=size,started=start,attempts=runs))
    save(temp/'usage.json',dict(usage))
    save(temp/'episodes-summary.json',{d.name:len(list(d.glob('*.json'))) for d in episodes.iterdir() if d.is_dir()})
    save(temp/'trace_audit.json',analyze(source))
    for name in ['start','deadline','budget.json','baseline','storage.jsonl','increment.jsonl']:
        shutil.copyfile(source/name,temp/name)
    for item in (source/'output').glob('*.json'):
        shutil.copyfile(item,temp/item.name)


if __name__=='__main__':
    from tempfile import TemporaryDirectory
    root=Path(sys.argv[1]).resolve()
    if (root/'output/done1.json').is_file():
        with TemporaryDirectory() as folder:
            snapshot(root,Path(folder))
            export(Path(folder))
    else:
        export(root)
