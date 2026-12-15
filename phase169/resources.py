"""Publish bounded aggregate resource and identity checks, excluding user or machine IDs."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
LOCAL=HERE.parent/'runs'/HERE.name
OUTPUT=HERE/'recorded'
read=lambda p:json.loads(p.read_text())


def report():
    start=int((LOCAL/'begin').read_text())
    rows=[]
    for p in sorted(LOCAL.glob('[0-9]*')):
        if not p.is_dir():
            continue
        b=read(p/'budget.json')
        checks=[json.loads(row) for row in (p/'storage.jsonl').read_text().splitlines()]
        last=(p/'run1.log').read_text().strip().splitlines()[-1].split()
        r=read(p/'complete.json') if (p/'complete.json').exists() else {}
        assert b['device']=='2' and b['start']>=start and b['deadline']<=start+82800
        end,rc,size=last[1:]
        assert last[0]=='finished' and int(rc)==int((p/'exit1').read_text())
        info=dict(job=int(p.name),code=int(rc),start_s=round(b['start']-start,2),end_s=round(float(end)-start,2),
                  bytes_after=int(size)-b['series_baseline'],device_peak=r.get('peak'),checks=len(checks),
                  available=min(v['free'] for v in checks),
                  max_observed=max(int(size),*[v['used'] for v in checks])-b['series_baseline'])
        for line in (p/'run1.log').read_text().splitlines():
            if line.startswith('simulation_seconds_steps '):
                info['replay_seconds']=float(line.split()[1])
                info['replay_steps']=int(line.split()[2])
        if 'results' in r:
            info['reload']={k:sum(y[k] for y in r['results']) for k in ('online','error','full','different')}
        if r.get('shifted'):
            info['thresholds']={k:sum(y[k] for y in r['shifted']) for k in ('online','error','full','different')}
        if 'inputs' in r and isinstance(r['inputs'],dict):
            info['activation']=r['inputs']
        assert info['max_observed']<12_000_000_000 and info['available']>250_000_000_000
        rows.append(info)
    summary=dict(baseline=b['series_baseline'],cap=12000000000,seconds=rows[-1]['end_s'],
                 jobs=rows,peak=max(i['max_observed'] for i in rows),gpu_peak=max(i['device_peak'] or 0 for i in rows))
    (OUTPUT/'resources.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('jobs',len(rows),'elapsed',summary['seconds'],'bytes',summary['peak'],'gpu',summary['gpu_peak'])


if __name__=='__main__':
    report()
