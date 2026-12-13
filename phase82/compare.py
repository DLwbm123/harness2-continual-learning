"""Exploratory choice of feature input, separate from intervention criteria."""
from assess import HERE,stage,choices,plans,POINTS
import json

def compare():
    path=stage(58)/"recorded"/"decisions.jsonl"
    y=[r["target"] for r in map(json.loads,path.read_text().splitlines())][9048:]
    r=list(map(json.loads,(HERE/"recorded"/"decisions.jsonl").read_text().splitlines()))
    arms=("long","direct","early")
    for j,t in enumerate(POINTS):
        inputs=[dict(target=g,**{a:row["fixed"][a][j] for a in arms}) for row,g in zip(r,y,strict=True)]
        summary=choices(inputs,*plans(580)[t:t+2],arms,(("early","direct"),("early","long")),820)
        for metric in ("joint","fine"):
            d=summary[metric]
            print(t+1,metric,d["correct"],{k:[round(i*100,2) for i in v] for k,v in d["diff"].items()})


if __name__=="__main__":
    compare()
