"""All edits are enumerated before the selected examples are known."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
def stage(n):
    return ROOT/(("phase" if (ROOT/"phase89").exists() else "trial")+str(n))

sys.path.insert(0,str(stage(89)))
from design89 import definition

def variants(field,now):
    label=field[0].replace("_"," ")
    return ("Just to clarify, "+now,
            "I haven't decided on the "+label+" yet. Could you ask me about it later?",
            now+" For the "+label+", I have no preference. Any option is fine with me.")


def read():
    d=json.loads((HERE/"inputs.json").read_text())
    assert set(d)=={"specs","archives","fresh"}
    questions=[]
    keys=[]
    for kind in ("archives","fresh"):
        for c,group in enumerate(d[kind]):
            for t,task in enumerate(group):
                for z,v in enumerate(task):
                    assert set(v)=={"spec","turns"}
                    bundle=d["specs"][v["spec"]]
                    for u,(prev,now) in enumerate(v["turns"]):
                        for j,f in enumerate(bundle["fields"]):
                            if kind=="archives":
                                for k,text in enumerate(variants(f,now)):
                                    assert len(text)<=700
                                    questions.append(definition(bundle,f,prev,text))
                                    keys.append([c,t,z+8,u,j,v["spec"],k])
                            else:
                                questions.append(definition(bundle,f,prev,now))
                                keys.append([c,t,z,u,j,v["spec"],-1])
    return [questions],keys
