"""The first user turn has no prior service to prepend."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'trial89'))
from design89 import definition


def load(folder):
    return json.loads((folder/'inputs.json').read_text())


def pack(c,tasks,specs):
    assert c==-5
    prompts,rows=[],[]
    for t,b in enumerate(tasks):
        assert len(b)==48
        for d,v in enumerate(b):
            assert v['prefix']=='' and v['turns'][0][0]==''
            spec=specs[str(v['spec'])]
            for h,(prev,now) in enumerate(v['turns']):
                for j,field in enumerate(spec['fields']):
                    prompts.append(definition(spec,field,prev,now))
                    rows.append((c,t,d,h,j,v['spec']))
    assert len(rows)==3769
    return np.array(rows,dtype=np.int32),prompts
