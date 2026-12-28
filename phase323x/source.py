"""Post hoc check of how many distinct loss constraints were actually available."""
from pathlib import Path
import json

def source():
    assert json.loads(Path('guard.exit').read_text())==0
    p=Path('output')
    result=[]
    for j in (3,4,5):
        pairs=json.loads((p/f'1.{j}.pairs').read_text())
        rows=json.loads((p/f'1.{j}.rows').read_text())
        by_scene=[sum(q['scene']%4==i for q in pairs) for i in (0,1)]
        active=[sum(q['i']//4==i and abs(q['adv'])>1.e-7 for q in rows) for i in (0,1)]
        assert sum(by_scene)==len(pairs) and len(rows)>0
        result.append(dict(stage=j,taught=by_scene,rl=active))
    return dict(coverage=result)

if __name__=='__main__':print(json.dumps(source()))
