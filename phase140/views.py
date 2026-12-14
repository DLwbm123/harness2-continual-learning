"""Only the unchanged neutral short input for the new tasks."""
from pathlib import Path
import sys
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def stage(n):
    return ROOT/(("phase" if (ROOT/"phase89").exists() else "trial")+str(n))


sys.path.insert(0,str(stage(89)))
from design89 import definition


def read():
    data=json.loads((HERE/"inputs.json").read_text())
    assert set(data)=={"specs","fresh"}
    prompts=[[]]
    rows=[]
    for t,task in enumerate(data["fresh"]):
        for d,v in enumerate(task):
            assert set(v)=={"turns","spec"}
            info=data["specs"][v["spec"]]
            for u,(a,b) in enumerate(v["turns"]):
                for j,field in enumerate(info["fields"]):
                    prompts[0].append(definition(info,field,a,b))
                    rows.append([-1,t,d,u,j,v["spec"],-1])
    return prompts,rows
