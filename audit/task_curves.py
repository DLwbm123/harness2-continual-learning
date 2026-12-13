"""Compact cross-experiment export. Do not count overlapping requests as new users."""
from pathlib import Path
import csv
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
BASIC=("0","8","32","128","M","L")
TIME=("time50","reached50","time70","reached70")


def rows(stages):
    for stage in stages:
        source=ROOT/f"phase{stage}"/"recorded"/"summary.json"
        s=json.loads(source.read_text())
        if stage==109:
            for key in ("real","local"):
                for j,h in enumerate([1,3,9]):
                    vals=[s["effects"][k][key]["means"][j] for k in BASIC+TIME]
                    yield [stage,"equal_volume_terminal",key,h,1152,*vals[:6],None,*vals[6:]]
            continue
        for part in ("arms","recipient","extra"):
            if part=="extra" and stage!=107:
                continue
            entries=s.get(part,{})
            if part=="extra":
                entries=entries["arms"]
            if "curves" in entries:
                entries={"learned":entries}
            for key,result in entries.items():
                if stage==105:
                    for j,h in enumerate([1,3,9]):
                        metrics=[result["effects"][k]["means"][j] for k in BASIC]
                        yield [stage,"equal_volume",key,h,1152,*metrics,*([None]*5)]
                    continue
                if "curves" not in result:
                    continue
                for h,metrics in enumerate(result["curves"]):
                    net=sum(metrics[1:])/3
                    if part=="recipient":
                        kind="recipient"
                    elif key=="native":
                        kind="native"
                    elif key=="matrix" and stage in (102,107):
                        kind="matched_matrix"
                    elif stage in (108,110,111):
                        kind="terminal_recipient" if key=="local" else "terminal"
                    else:
                        kind="matrix"
                    bwt=result.get("final_minus_first",{}).get("interval",[None])[0]
                    times=[None]*4
                    if stage in (108,111):
                        times=[result["until"][t]["stable"][k]["means"][h]
                               for t in ("50","70") for k in ("count","achieved")]
                    yield [stage,kind,key,h,128*h,*metrics,net,net-metrics[0],bwt,*times]


def export(stages):
    path=ROOT/"audit"/"task_curves.csv"
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["stage","setting","method","prior_domains","prior_requests",
                    "acc_0","acc_8","acc_32","acc_128","mean_after_feedback",
                    "mean_minus_initial","overall_old_final_minus_initial",
                    "feedback_stable50_capped","rate_stable50","feedback_stable70_capped","rate_stable70"])
        for row in rows(stages):
            assert len(row)==16
            w.writerow([("" if v is None else round(v,9) if isinstance(v,float) else v) for v in row])
    print(path.name)


if __name__=="__main__":
    export([int(k) for k in sys.argv[1:]] or list(range(101,112)))
