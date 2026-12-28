"""Read only the training-side diagnostics. No command content or actual problem names leave the machine."""
from pathlib import Path
import json
from common import load,OUT
from prepare import definition
from bank import rebuild,ACTIVE
from sample import jobs

def collect():
    start=load(Path('start'))
    assert load(Path('deadline'))==start+21600 and load(Path('guard.exit'))==0
    events=[json.loads(t) for t in Path('resources.jsonl').read_text().splitlines()]
    assert start<=events[0]['at']<=events[-1]['at']<start+21600
    peak=max(r['bytes'] for r in events)
    assert peak<5000000000
    bank,teach,stats=rebuild()
    corpus=definition(bank,teach,stats)
    assert corpus==load(OUT/'fixed')
    rows=[]
    steps=0
    used=set()
    for side in range(2):
        assert load(OUT/f'{"57"[side]}.1.done')['ok']==1
        for j in ACTIVE:
            items=jobs(bank,j,side)
            for off in range(0,len(items),8):
                group=load(OUT/f'{j}.{side}.{off}.step')
                arms=[load(OUT/f'{j}.{side}.{a}.{off}.draw') for a in range(4)]
                steps+=group['steps']
                for r,k,res in zip(group['data'],items[off:off+8],zip(*arms,strict=True),strict=True):
                    i,h=k
                    assert k==(r['i'],r['h']) and h==side^((i+j)%2)
                    assert (j,i,h) not in used and j!=bank[i]['stage']
                    used.add((j,i,h))
                    commands=list(dict.fromkeys([bank[i]['case']['commands'][0]]+
                        [x['cmd'] for x in res if x['cmd'] is not None]))
                    for a,x in enumerate(res):
                        assert (x['i'],x['h'])==k and x['attempts'] in (1,2)
                        cmd=x['cmd']
                        assert r['cmd'][a]==(commands.index(cmd) if cmd is not None else -1)
                        if cmd is None:assert r['o'][a]==0
                        assert r['tokens'][a]==x['tokens'] and x['tokens']<=640*x['attempts']
                    assert set(r['o'])<={0,1} and len(set(zip(r['cmd'],r['o'])))==len(set(r['cmd']))
                    rows.append(dict(r,update=j))
    assert len(used)==2*sum(len(jobs(bank,j,0)) for j in ACTIVE)
    parts=[load(OUT/f'readout.{j}') for j in ACTIVE]
    for j,r in zip(ACTIVE,parts,strict=True):
        assert r['counts']==stats and r['stage']==j and len(r['read'])==4
        assert all(z['response']['mean_kl']<=.02 and len(z['other'])==len(bank)
                   and len(z['train'])==len(teach[j]) for z in r['read'])
    peaks=[load(OUT/f'{a}.ok')['sampled_peak_mib'] for a in ('3.local','4.local','5.local','5.draw','7.draw')]
    return dict(corpus=corpus,parts=parts,rows=rows,cost=dict(bytes=peak,seconds=events[-1]['at']-start,
                tokens=sum(sum(r['tokens']) for r in rows),paths=4*len(rows),steps=steps,peak_mib=peaks))

if __name__=='__main__':print(json.dumps(collect(),allow_nan=False,separators=(',',':')))
