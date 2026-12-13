"""Post-score ceilings with the private references. Print only counts, never a value or its position."""
from collections import Counter
from program92 import ROOT,HERE,WAYS,norm,units,locate
from assess import compute
import json


def audit(cases,refs):
    totals=Counter()
    mismatch=Counter()
    # First failure when an exact value was available with the same write/no-write schedule.
    internal=ROOT/"runs"/HERE.name/"decisions.jsonl"
    with internal.open() as f,(HERE/"recorded"/"decisions.jsonl").open() as g:
        for raw,dumped in zip(f,g,strict=True):
            tag,i,proposals=json.loads(raw)
            if tag!="dev6" and not tag.startswith("last"):
                continue
            packed=json.loads(dumped)
            assert packed[:2]==[tag,i]
            report=compute(packed)
            case=cases[i]
            ref=refs[5477+i]
            n=len(ref["end"])
            arbitrary=[{""} for _ in range(n)]
            bounded=[{""} for _ in range(n)]
            gated=[{""} for _ in range(n)]
            actual=[""]*n
            passed=True
            problem=None
            for (_,user),truth,actions in zip(case["turns"],ref["state"],proposals,strict=True):
                text=norm(user)
                words=units(text)
                for j,(target,(gate,*p)) in enumerate(zip(truth,actions,strict=True)):
                    valid=set(target or [""])
                    candidates={v for v in target if v and v in text}
                    complete={v for v in candidates if locate(text,words,v) is not None}
                    for cache,available in ((arbitrary,candidates),(bounded,complete)):
                        if cache[j]:
                            cache[j]=(cache[j]|available)&valid
                    if gated[j]:
                        gated[j]=(complete if gate else gated[j])&valid
                    start,end=p[WAYS.index("repair")]
                    if gate:
                        actual[j]=text[start:end]
                    if passed and actual[j] not in valid:
                        if gate and complete:
                            guess=actual[j]
                            if any(guess in v for v in complete):
                                problem="short_single" if len(units(guess))==1 else "short_multi"
                            elif any(v in guess for v in complete):
                                problem="extra_context"
                            else:
                                problem="other"
                        else:
                            problem="prior_or_action"
                        passed=False
            assert int(passed)==report["metrics"]["repair"]["joint"]
            assert all(arbitrary)>=all(bounded)>=all(gated)>=passed
            if all(gated) and not passed:
                mismatch[problem]+=1
            totals.update(n=1,literal=int(all(arbitrary)),unit_boundaries=int(all(bounded)),
                          fixed_gate=int(all(gated)),deployed=int(passed))
    assert totals["n"]==1040 and totals["literal"]==907
    assert sum(mismatch.values())==totals["fixed_gate"]-totals["deployed"]
    return totals,mismatch


if __name__=="__main__":
    base=ROOT/"runs"/"phase83"
    cases=json.loads((base/"inputs.json").read_text())["dev"]
    refs=json.loads((base/"reference.json").read_text())
    print(*audit(cases,refs))
