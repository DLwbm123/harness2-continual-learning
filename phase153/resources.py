"""Reduce private controller logs to a small public resource / consistency record."""
import json
from datetime import datetime,timezone,timedelta
from audit_blind import OUT,PUB,job,read

BASE=47_727_816_704
SEQUENCE=(153,154,155,156,157,158,159,161,160,162,163,164,165,166,167,168)


def china(ts):
    return datetime.fromtimestamp(ts,timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def main():
    began=float((OUT/'start').read_text())
    last=began
    rows=[]
    for n in SEQUENCE:
        d=OUT/str(n)
        budget=read(d/'budget.json')
        meta=job(n)
        assert budget['series_baseline']==BASE and budget['device']=='2'
        log=(d/'run1.log').read_text().splitlines()
        started=float(next(s for s in log if s.startswith('launch ')).split()[1])
        _,end,status,used=next(s for s in reversed(log) if s.startswith('finished ')).split()
        assert status=='0'
        end=float(end)
        assert last<=started<=meta['sealed']<=end<budget['deadline']<=began+82800
        last=end
        samples=[json.loads(v) for v in (d/'storage.jsonl').read_text().splitlines()]
        high=max(int(used),*(s['used'] for s in samples))
        low=min(s['free'] for s in samples)
        assert high<BASE+12_000_000_000 and low>250_000_000_000
        rows.append(dict(job=n,start=china(started),end=china(end),wall_seconds=end-started,
                         recorded_peak_bytes=meta['peak'],observations=len(samples),free_min=low,
                         root_used_end=int(used),peak_increment=high-BASE))
    audit=job(164)['results']
    extra=job(168)['results']
    final=read(OUT/'footprint.json')
    assert 0<final['root_used']-BASE<12_000_000_000 and 0<final['stages']<12_000_000_000
    summary=dict(start=china(began),end=china(last),elapsed_seconds=last-began,
                 max_recorded_peak_bytes=max(q['recorded_peak_bytes'] for q in rows),
                 max_growth=max([q['peak_increment'] for q in rows]+[final['root_used']-BASE]),
                 root_baseline=BASE,root_growth=final['root_used']-BASE,
                 stages=final['stages'],free_bytes=final['free'],gpu='2',jobs=rows,
                 adaptation=job(153)['adaptation_dialogues'],sensitivity=job(157),
                 fresh_mismatch=job(159)['mismatch'],native_positions=job(160)['positions'],
                 native_frozen_flips=job(160)['base_flips'],extra_mismatch=job(162)['mismatch'],
                 auxiliary_replay=job(163)['mismatch'],batch_old=job(165)['old'],
                 batch_new=job(165)['base_flips'],cross_layout=job(166)['mismatch'],
                 cross_replay=job(167)['mismatch'],
                 cross_mounted=dict(endpoints=len(extra),online=sum(r['online'] for r in extra),
                              changed=sum(r['error'] for r in extra),cached=sum(r['full'] for r in extra),
                              differences=sum(r['different'] for r in extra),rows=extra),
                 mounted=dict(endpoints=len(audit),online=sum(r['online'] for r in audit),
                              changed=sum(r['error'] for r in audit),cached=sum(r['full'] for r in audit),
                              differences=sum(r['different'] for r in audit),rows=audit))
    summary['sensitivity'].pop('sealed')
    (PUB/'resources.json').write_text(json.dumps(summary,indent=1)+'\n')
    print({k:v for k,v in summary.items() if not isinstance(v,(dict,list))})


if __name__=='__main__':
    main()
