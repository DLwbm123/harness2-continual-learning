"""Export aggregate counts from a finished run. The working directory is the compute root."""
import json,sys,subprocess
from pathlib import Path

d=Path(sys.argv[1]).resolve()
assert d.resolve().parent==Path.cwd()
def run(*cmd):
    return subprocess.check_output(cmd,text=True).strip()

o=d/'output'
def load(f):return json.loads((o/Path(f).name).read_text())
n=len(list(d.glob('pid*')))
exits=[int((d/f'exit{i}').read_text()) for i in range(1,n+1)]
assert n and exits[-1]==0
size=int(run('du','-s','-B1',str(d)).split()[0])
log=[json.loads(l) for l in (d/'increment.jsonl').read_text().splitlines()]
res=load('done0.json')
res.update(device=json.loads((d/'budget.json').read_text())['device'],exits=exits,
           final_bytes=size,sampled_max_bytes=max([size]+[q['bytes'] for q in log]),
           root_delta=int(run('du','-s','-B1','.').split()[0])-int((d/'baseline').read_text()),
           root_elapsed=(d/f'exit{n}').stat().st_mtime-int((d/'origin').read_text()))
keys=['seed','arm','checkpoint','n','fsr','amr','pooled','wins','flips','correct','applicable','full','tools','stop']
cells=[{k:r[k] for k in keys} for r in [load(x) for x in sorted(o.glob('??-???-*.json'))]]
heads=[]
for x in sorted(o.glob('train-*.json')):
 h=load(x)
 _,seed,arm,i=x.stem.split('-')
 heads.append(dict(seed=int(seed),n=int(i),arm=arm,rank=h['rank'],norm=h['norm'],examples=h['rows'],
              columns=h['columns'],selected=len(h['saved']),directions=h['directions']))
data=dict(cells=cells,heads=heads,resources=res,retrieval=load('retrieval.json'))
print(json.dumps(data,allow_nan=False))
