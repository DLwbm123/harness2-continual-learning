"""Construct isolated single-turn prompts. Only historical text gets a backward view."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
def stage(n):
    return ROOT/(("phase" if (ROOT/"phase89").exists() else "trial")+str(n))

sys.path.insert(0,str(stage(89)))
from design89 import definition
from spec78 import ask, prompt


def read():
    d = json.loads((HERE/"inputs.json").read_text())
    assert set(d)=={"specs","groups"} and list(map(len,d["groups"]))==[12,11]
    prompts=[[],[],[]]
    mapping=[]
    for r,g in enumerate(d["groups"]):
        for a,rows in enumerate(g):
            assert len(rows)==96
            for i,row in enumerate(rows):
                assert set(row)=={"spec","turns"}
                bundle=d["specs"][row["spec"]]
                for t,(before,now) in enumerate(row["turns"]):
                    for j,field in enumerate(bundle["fields"]):
                        probes=-1
                        prompts[0].append(definition(bundle,field,before,now))
                        prompts[1].append(prompt(bundle,field,before,now,True))
                        if i<48 and t:
                            probes=len(prompts[2])
                            prompts[2].append(ask(bundle,field,before))
                        mapping.append([r,a,i,t,j,row["spec"],probes])
    return prompts,mapping
