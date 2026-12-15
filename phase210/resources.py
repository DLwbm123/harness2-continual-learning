"""Sanitize the local guard snapshots. No commands, paths, file contents or host identities in output."""
from datetime import datetime,timezone,timedelta
import json
from report import REC,save

PRIVATE=REC.parents[1]/'runs'/'phase210'


def time_in_beijing(t):
    return datetime.fromtimestamp(t,tz=timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def verification(items):
    assert all(q['error']<.02*q['online'] and q['different']<.001*q['full'] for q in items)
    return {k:sum(q[k] for q in items) for k in ('online','error','full','different')}


def run(last=235,first=210,directory=PRIVATE):
    start=int((PRIVATE/'begin').read_text())
    base=49_964_781_568
    deadline=start+82800
    if first!=210:
        start=json.loads((directory/str(first)/'budget.json').read_text())['start']
    scans=[]
    jobs=[]
    last_end=start
    for n in range(first,last+1):
        folder=directory/str(n)
        read=lambda path:(folder/path).read_text().strip()
        limits=json.loads(read('budget.json'))
        status=int(read('exit1'))
        assert limits['device']=='2' and limits['series_baseline']==base
        line=read('run1.log').splitlines()[-1].split()
        assert line[0]=='finished' and int(line[2])==status
        end=float(line[1])
        assert last_end<=limits['start']<end<limits['deadline']<=deadline
        last_end=end
        points=[json.loads(s) for s in read('storage.jsonl').splitlines()]
        scans.extend(points)
        used=max([p['used'] for p in points]+[int(line[3]),limits['baseline']])
        item=dict(job=n,code=status,begin=time_in_beijing(limits['start']),end=time_in_beijing(end),
                  wall_s=round(end-limits['start'],3),observations=len(points),
                  max_observed_growth=used-base,at_exit=int(line[3])-base,allowance=limits['expected'])
        if n==first:
            first_bytes=limits['baseline']
        if status:
            assert n==219 and "KeyError: 'table" in read('run1.log')
            item['failure']='registry key missing before adaptation, repeated unchanged as 220/221'
        else:
            d=json.loads(read('complete.json'))
            assert d['gpu']=='2' and d['train_gt'] is False and limits['start']<d['sealed']<=end
            item.update(compute_s=round(d['seconds'],3),peak_allocated=d['peak'])
            if 'results' in d:
                item['check']=verification(d['results'])
                item['offset']=verification(d['shifted'])
            if isinstance(d.get('inputs'),dict):
                item['capture']=d['inputs']
            if 'mismatch' in d:
                item['mismatch']=d['mismatch']
                item['seed']=d.get('seed',350)
        jobs.append(item)
    def pooled(key,minimum):
        batch=[q[key] for q in jobs if key in q and q['job']>=minimum]
        return {k:sum(d[k] for d in batch) for k in ('online','error','full','different')}
    assert max(x['max_observed_growth'] for x in jobs)<12_000_000_000
    assert min(v['free'] for v in scans)>250_000_000_000
    return dict(stage_growth_from_first_job=jobs[-1]['at_exit']+base-first_bytes,
                initial_job_bytes=first_bytes,begin=time_in_beijing(start),end=time_in_beijing(last_end),
                elapsed_s=round(last_end-start,2),wall_s=sum(x['wall_s'] for x in jobs),
                samples=len(scans),baseline_bytes=base,window_seconds=82800,guard_bytes=12_000_000_000,
                observed_peak_bytes=max(x['max_observed_growth'] for x in jobs),
                final_bytes=jobs[-1]['at_exit'],free_min_bytes=min(v['free'] for v in scans),
                gpu_peak_bytes=max(x.get('peak_allocated',0) for x in jobs),
                all_native=pooled('check',210),all_offset=pooled('offset',210),
                test_native=pooled('check',225),test_offset=pooled('offset',225),
                runs=len(jobs),errors=sum(x['code']!=0 for x in jobs),jobs=jobs)


if __name__=='__main__':
    result=run()
    save('resources.json',result)
    result.pop('jobs')
    print(result)
