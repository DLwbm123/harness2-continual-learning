"""Describe when a past pseudo-target changed. This does not measure a weight's learning rate."""
from collections import Counter
from pathlib import Path
import json

SOURCE=Path(__file__).resolve().parents[1]/"phase61"/"recorded"/"decisions.jsonl"


def timing(rows,column):
    counts=Counter()
    for r in rows:
        y=r["target"]
        z=[v[column] for v in r["revisions"]]
        assert len(z)==7-r["step"] and z[0]==r["early"]
        edits=[d for d in range(1,len(z)) if z[d]!=z[d-1]]
        counts["initially_correct"]+=int(z[0]==y)
        counts["finally_correct"]+=int(z[-1]==y)
        if not edits:
            continue
        counts["ever"]+=1
        counts["first_edit_lag",edits[0]]+=1
        counts["multiple"]+=int(len(edits)>1)
        if z[0]==z[-1]:
            counts["returned"]+=1
        elif z[0]==y:
            counts["lost"]+=1
        elif z[-1]==y:
            counts["fixed"]+=1
            counts["first_correct_lag",z.index(y)]+=1
            counts["last_correction_lag",edits[-1]]+=1
        else:
            counts["other_error"]+=1
    assert counts["finally_correct"]-counts["initially_correct"]==counts["fixed"]-counts["lost"]
    assert counts["ever"]==sum(counts[k] for k in ("returned","fixed","lost","other_error"))
    print("records",len(rows),{k:v for k,v in counts.items() if isinstance(k,str)})
    for name in ("first_edit_lag","first_correct_lag","last_correction_lag"):
        print(name,*[counts[name,d] for d in range(1,7)])


def main():
    with SOURCE.open() as handle:
        rows=[r for r in map(json.loads,handle) if r["step"]<7]
    first=[r for r in rows if r["step"]==0]
    assert len(rows)==9048 and len(first)==1292
    for column,name in ((0,"all"),(3,"separate")):
        print(name)
        timing(rows,column)
        timing(first,column)


if __name__=="__main__":
    main()
