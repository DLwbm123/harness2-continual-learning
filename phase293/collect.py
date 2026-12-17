"""Export only anonymous results from local copies of attempt output folders."""
from pathlib import Path
import json
import sys
from score import ROOT, STATES, read, results
from diagnose import split_check


def save(filename, value):
    (ROOT/filename).write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False)+"\n")


def export(first, second, retail, paired=None):
    ROOT.mkdir(exist_ok=True)
    old=results(first)
    assert set(old["selected"].values()) == {"raw"}
    baseline = {"selected":old["selected"], "reason":"local adviser count limit",
                "first_proposal_adviser_counts":{"s":3,"v":5,"p":4},
                "history":{x:read(first, x+"-selected")["history"] for x in ("s","v","p")}}
    save("initial_attempt.json",baseline)
    assert read(second,"done1")["complete"]
    assert read(first,"allocation")==read(second,"allocation")
    assert read(first,"labels")==read(second,"labels")
    save("structure.json",split_check(second,retail))
    for key in ("allocation","labels","s-selected","v-selected","p-selected","done1"):
        save(key+".json",read(second,key))
    for label in STATES:
        for difficulty in ("simple","complex"):
            key=label+"-"+difficulty
            block=read(second,key)
            assert all(set(row)<=set("id ok db nl assertions end turns tools errors malformed calls retry".split())
                       for row in block["rows"])
            if label=="raw":
                assert [x["ok"] for x in block["rows"]]==[x["ok"] for x in read(first,key)["rows"]]
            save(key+".json",block)
    results(ROOT)
    audit=[]
    paths=[first,second]
    if paired is not None:
        from opening_score import compare
        assert read(paired,"done1")["complete"]
        paths.append(paired)
        (ROOT/"paired").mkdir(exist_ok=True)
        for label in ("vanilla","protected"):
            for difficulty in ("simple","complex"):
                key=label+"-"+difficulty
                block=read(paired,key)
                assert set(block)=={"state","rows","route","original"}
                assert all(set(row)<=set("id ok db nl assertions end turns tools errors malformed calls retry".split())
                           for row in block["rows"])
                save("paired/"+key+".json",block)
        save("paired/summary.json",compare(ROOT))
    for path in paths:
        status=read(path,"telemetry")
        assert status["attempts"][-1]["exit"]=="0"
        values=[json.loads(line)["bytes"] for line in (path/"increment.jsonl").read_text().splitlines()]
        samples=[json.loads(line) for line in (path/"storage.jsonl").read_text().splitlines()]
        baseline=int((path/"baseline").read_text())
        audit.append(dict(exit_codes=[a["exit"] for a in status["attempts"]], sample_peak=max(values),
                          final_allocated=status["size"], budget_start=status["started"], guard_start=int(read(path,"budget")["start"]),
                          last_log_utc=int(status["attempts"][-1]["last"]),
                          guard_samples=len(samples),
                          root_delta_max_vs_start=max(x["used"]-baseline for x in samples),
                          episodes_on_disk=read(path,"episodes-summary"),
                          reused_raw_episodes=read(first,"episodes-summary")["raw"] if path==second else 0,
                          token_usage=read(path,"usage")))
    budget=int((first/"deadline").read_text())
    assert all(budget==int((path/"deadline").read_text()) for path in paths)
    assert audit[-1]["last_log_utc"] < budget
    assert sum(max(x["sample_peak"],x["final_allocated"]) for x in audit)<50_000_000_000
    save("resources.json", dict(device_index=7, deadline=budget,
                                 wall_seconds=audit[-1]["last_log_utc"]-audit[0]["budget_start"],
                                 total_allocated=sum(x["final_allocated"] for x in audit),
                                 usage_by_attempt=audit))


if __name__=="__main__":
    export(*map(Path,sys.argv[1:]))
