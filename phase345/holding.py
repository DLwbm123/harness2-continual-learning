"""On held-object prefixes, distinguish when delivery is possible from when it is not."""
from pathlib import Path
import json
from junctions import group

def partition(root):
    cases=json.loads((root/'cases.json').read_text())
    blocks={}
    for x in cases:
        name=group(x)
        if not name.endswith('_hold'):continue
        yes=any(c.split()[0] in ('move','put') and c.split()[1]==x['word'] and
            c.split()[-2]==x['dst'] for c in x['menu'])
        key=name+('_yes' if yes else '_no')
        blocks.setdefault(key,[]).append(x['idx'])
    out={}
    for net in ('n4','M0','F','P'):
        rows=json.loads((root/'output'/('probe'+net+'.json')).read_text())['actions']
        for key,ids in blocks.items():
            def toward(t,i):
                if not t:return False
                words=t.split()
                command=('move','put') if key.endswith('_yes') else ('go',)
                return words[0] in command and words[-2]==cases[i]['dst']
            samples=[(i,t) for i in ids for t in rows[i]]
            out.setdefault(key,{})[net]=dict(n=len(samples),toward=sum(toward(t,i) for i,t in samples),
                            failed=sum(not t for i,t in samples))
    return out

if __name__=='__main__':print(json.dumps(partition(Path('.'))))
