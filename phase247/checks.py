def runtime(r,n):
    d=r/str(n)
    assert (d/'exit1').read_text().strip()=='0'
    budget=json.loads((d/'budget.json').read_text())
    rows=[json.loads(x)for x in (d/'storage.jsonl').read_text().splitlines() if x.strip()]
    done=[line.split()for line in (d/'run1.log').read_text().splitlines() if line.startswith('finished ')]
    assert len(done)==1
    finish=float(done[0][1]);stop=int(done[0][-1])
    assert int(done[0][-2])==0
    return dict(job=n,exit=0,seconds=round(finish-budget['start'],2),
             series_delta_at_exit=stop-budget['series_baseline'],
             series_max_sampled_bytes=max([stop]+[s['used']for s in rows])-budget['series_baseline'],
             below_deadline=finish<budget['deadline'])

from pathlib import Path
import json
def summary(r,selected):
    fitted=json.loads((r/str(selected['train'])/'complete.json').read_text())
    pred=json.loads((r/str(selected['blind'])/'complete.json').read_text())
    assert all(s['argmax']==0 and s['error']<.0005 for s in fitted['validation'].values())
    assert fitted['cfg']['seeds']==pred['cfg']['seeds']
    training={}
    for seed,seq in fitted['logs'].items():
        steps=sum(t['steps']for t in seq)
        training[seed]=dict(steps=steps,shadow_steps=seq[0]['steps']+3*(steps-seq[0]['steps']),
                     total_executed=sum(t['steps']*sum(t['counts'].values())for t in seq),
                     branch=[t['arm']for t in seq])
    return dict(trained=fitted['cfg'],training=training,validation=fitted['validation'],
                blind=pred['stats'],count=pred['count'],
                resources=[runtime(r,j)for j in selected['jobs']])
if __name__=='__main__':
    d=Path(__file__).resolve().parent/'recorded'
    d.mkdir(exist_ok=True)
    stats=summary(Path('runs/phase247'),dict(train=251,blind=253,jobs=[248,249,250,251,253]))
    (d/'checks.json').write_text(json.dumps(stats,allow_nan=False,indent=2)+'\n')
    print(stats['resources'])
