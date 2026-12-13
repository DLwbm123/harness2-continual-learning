"""Post-score representational ceilings. Only prints aggregates, never utterances or strings."""
from plan83 import HERE,ROOT,norm
from assess import follow
from collections import Counter
import json


def study():
    folder=ROOT/"runs"/HERE.name
    data=json.loads((folder/"inputs.json").read_text())
    refs=json.loads((folder/"reference.json").read_text())
    values=Counter()
    fields=Counter()
    all_scores=list(map(json.loads,(HERE/"recorded"/"decisions.jsonl").read_text().splitlines()))
    for row in all_scores:
        task,i,service,turns,end=row
        if task!="dev6" and not task.startswith("last"):
            continue
        case=data["dev"][i]
        spec=data["specs"][case["spec"]]
        ref=refs[5477+i]
        assert service==ref["service"]
        q=follow(row)
        possible=[{""} for v in end]
        used=[]
        failed=False
        for (prev,user),target in zip(case["turns"],ref["state"],strict=True):
            words=norm(user)
            used.append(words)
            for j,group in enumerate(target):
                if not possible[j]:
                    continue
                offered={v for v in group if v and v in words}
                possible[j]=(possible[j]|offered)&set(group or [""])
                if not possible[j]:
                    fields[spec["fields"][j][0]]+=1
                    if not failed:
                        values["first_missing"]+=int(bool(group) and not offered)
                        values["first_reset"]+=int(not group)
                        failed=True
        literal=all(possible)
        current=all(any(v in line for line in used) for v in ref["end"])
        actual=q["counts"]["reachable"]
        assert literal>=actual and current>=q["counts"]["call_possible"]
        values.update(n=1,literal=int(literal),possible=actual,
                      call_literal=int(current),call_available=q["counts"]["call_possible"])
    assert values["n"]==1040
    return values,fields


if __name__=="__main__":
    totals,fields=study()
    print(totals)
    print("most frequent field names with a missing literal transition",fields.most_common(10))
