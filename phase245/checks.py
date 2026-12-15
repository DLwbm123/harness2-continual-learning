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
import json
from pathlib import Path
def report(r,plan):
    out={}
    for name,config in plan.items():
        rows=[]
        for n in config:
            status=runtime(r,n)
            q=json.loads((r/str(n)/'complete.json').read_text())
            status['rollouts']=q['stats']
            if 'checks' in q:
                status['fit']=q['fit']
                status['checks']=q['checks']
                for seq in q['checks'].values():
                    assert all(x['same_sign']==0 and x['same_error']<.0005 for x in seq.values())
            else:
                status['eval']=q['keys']
            rows.append(status)
        out[name]=rows
    return out
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    results=report(Path('runs/phase245'),json.loads((root/'runs.json').read_text()))
    (root/'recorded'/'checks.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    for key,rows in results.items():
        for v in rows:print(key,v['job'],v['seconds'],v['series_delta_at_exit'])
