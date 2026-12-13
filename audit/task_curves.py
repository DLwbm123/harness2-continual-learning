"""A compact cross-experiment export. Never combine overlapping requests as new users."""
from pathlib import Path
import csv
import json
import sys

ROOT=Path(__file__).resolve().parents[1]


def rows(stages):
    for stage in stages:
        source=ROOT/f"phase{stage}"/"recorded"/"summary.json"
        s=json.loads(source.read_text())
        for part in ("arms","recipient"):
            entries=s.get(part,{})
            if "curves" in entries:
                entries={"learned":entries}
            for key,result in entries.items():
                if stage==105:
                    for j,h in enumerate([1,3,9]):
                        metrics=[result["effects"][k]["means"][j] for k in ("0","8","32","128","M","L")]
                        yield [stage,"equal_volume",key,h,1152,*metrics,None]
                    continue
                if "curves" not in result:
                    continue
                for h,metrics in enumerate(result["curves"]):
                    net=sum(metrics[1:])/3
                    kind="recipient" if part=="recipient" else "native" if key=="native" else "matrix"
                    bwt=result.get("final_minus_first",{}).get("interval",[None])[0]
                    yield [stage,kind,key,h,128*h,*metrics,net,net-metrics[0],bwt]


def export(stages):
    path=ROOT/"audit"/"task_curves.csv"
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["stage","setting","method","prior_domains","prior_requests",
                    "acc_0","acc_8","acc_32","acc_128","mean_after_feedback",
                    "mean_minus_initial","overall_old_final_minus_initial"])
        for row in rows(stages):
            w.writerow([("" if v is None else round(v,9) if isinstance(v,float) else v) for v in row])
    print(path.name)


if __name__=="__main__":
    export([int(k) for k in sys.argv[1:]] or list(range(101,107)))
