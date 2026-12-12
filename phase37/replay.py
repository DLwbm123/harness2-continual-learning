"""Offline replay from public actions. Does not load a model or launch any process."""
import gzip
import json
from pathlib import Path
import importlib.util
from itertools import groupby
from context import HERE,prepare,decisions,prior

spec=importlib.util.spec_from_file_location("score37",HERE/"analyze.py")
score=importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def read(file):
    with gzip.open(HERE/"recorded"/(file+".jsonl.gz"),"rt") as f:
        yield from map(json.loads,f)


def verify():
    # Do not pass the evaluator's audit flags to the forecasting rule.
    observations=({k:r[k] for k in ("initial","step","cycle","site","parsed","domain","index")}
                  for r in read("calls"))
    lookup=score.programs()
    rows=[]
    saved=iter(read("bindings"))
    for (domain,index),group in groupby(observations,lambda x:(x["domain"],x["index"])):
        seq=80+index%8
        for forecast in prepare(group):
            row=next(saved)
            assert (domain,index)==(row["domain"],row["index"])
            assert all(v==row[k] for k,v in forecast.items() if k!="decisions")
            bindings,conflict=decisions(forecast,row.get("frozen"),row.get("learned"))
            assert bindings==row["decisions"] and conflict==row["conflict"]
            tag=f'37/{index}/{row["cycle"]}/{row["step"]}'
            for stage,ok in score.execute(lookup,domain,seq,tag,row["target"],row["truth"],bindings):
                rows.append(dict(domain=domain,index=index,kind=prior.regime(seq),ok=ok))
    assert next(saved,None) is None and len(rows)==17280
    for k in rows[0]["ok"]:
        print(k,sum(r["ok"][k] for r in rows),len(rows))
    for name in ("local","nearest","vote","frozen"):
        print(name,score.paired(rows,"selective",name))


if __name__=="__main__":
    verify()
