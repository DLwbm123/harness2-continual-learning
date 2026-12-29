"""Small local transactional contracts for one run."""
import time,json,os
from pathlib import Path
OUT=Path('output')
def log(*args):
    print(time.strftime('%FT%TZ',time.gmtime()),*args,flush=True)
def save(p,x):
    p=Path(p)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    tmp.replace(p)
def read(p):return json.loads(Path(p).read_text())
def out(k):return OUT/(k+'.json')
def weights(k):return str(OUT/('entry'+k)) if k and k!='base' else None
def sim_targets(part,families):
    split=read('split.json')
    assert part in ('train','theta','cards','test')
    assert part!='test' or Path('sealed').exists()
    return [(f,q,item) for f in families for q,item in enumerate(split[part][f])]
def visible(goal,seq,menu):
    from template import render
    return render(read('template.json'),seq['full'],seq['actions'],goal,menu)
