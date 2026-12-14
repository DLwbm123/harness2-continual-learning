"""Make publication-safe run totals from the private guard logs."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'runs'/'phase150'


def read(d,k):
    return json.loads((d/(k+'.json')).read_text())


def main():
    base=47215599616
    start=float((OUT/'start').read_text())
    rows=[]
    steps=[]
    for k in (150,151,152):
        d=OUT/str(k)
        b=read(d,'budget')
        info=read(d,'complete')
        rc=int((d/'exit1').read_text())
        assert int(b['device'])==2 and rc==0 and b['deadline']<=start+5400
        line=(d/'run1.log').read_text().strip().splitlines()[-1].split()
        assert line[0]=='finished' and int(line[2])==rc
        end=float(line[1])
        rows.extend(json.loads(r) for r in (d/'storage.jsonl').read_text().splitlines())
        steps.append(dict(stage=k,peak_pytorch_bytes=info['peak'],seconds=info['seconds'],
                          wall_seconds=end-b['start'],status=rc))
    # Measured when all jobs had exited. Independent directory usage via du -s -B1.
    sizes=[508145664,4030464,40960]
    total=47727816704
    high=max(total,max(r['used'] for r in rows))
    assert high<48000000000 and end-start<5400 and sum(sizes)==total-base
    run=read(OUT/'150','complete')
    audit=read(OUT/'152','complete')['records']
    results=dict(gpu=2,device=run['device'],baseline_bytes=base,final_bytes=total,
                 delta_bytes=total-base,stages=steps,stage_bytes=sizes,
                 high_bytes=high,limit_added_bytes=50000000000,root_limit_bytes=48000000000,
                 lowest_free_bytes=min(r['free'] for r in rows),checks=len(rows),max_seconds=5400,
                 seconds_to_last_exit=end-start,failed_setup=int((OUT/'151'/'attempt1'/'exit1').read_text()),
                 positions=run['n'],tokens=run['tokens'],base_mismatch=run['n']-run['match'],
                 role_lessons=run['relations'],recheck={k:sum(r[k] for r in audit) for k in
                 ('checks','different','live','live_different','sampled_different')})
    print(json.dumps(results,indent=2))
    (HERE/'recorded'/'resources.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
