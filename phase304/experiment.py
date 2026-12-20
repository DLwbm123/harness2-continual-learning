"""Fresh initial solver and independent, blinded re-judgment on a frozen set."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time

H = Path(__file__).resolve().parent
REF = H.parent / "trial303"
sys.path.extend([str(REF), str(H.parent)])

import torch
from actor import js, interact
from methods import ASSESS, JUDGE, Arm
from cohort import SEEDS
from trial303 import experiment as reference
from trial303.experiment import (Trial, read, write, SNAP, Dataset, visible_tools,
                                 stable_order, build_evaluation_report)
from policy import Local

REC = H / "record"
OUT = H / "output"
# Trial.score writes via the defining module. Redirect within this process only.
assert reference.H == REF and REC.parent == H and H != REF
reference.REC = REC
assert Trial.score.__globals__["REC"] == REC


def checkpoint(net, kind, name, data):
    # One atomic result is one resume unit. Incomplete units are recomputed on restart.
    obj = dict(kind=kind, name=name, seconds=int(time.time()), meters=net.meters, data=data)
    write(OUT / (name + ".json"), obj)
    print(json.dumps({k: v for k, v in obj.items() if k != "data"}), flush=True)


def solve(net, ds, cohort, seed):
    groups = []
    for k, spec in enumerate(cohort):
        key = spec["family"]
        tests = stable_order(ds.instances(key, "test"), key, seed)
        assert len(tests) == 5 and all(item["split"] == "test" for item in tests)
        tools = ds.tools(key)
        f = SimpleNamespace(tools=tools, public=visible_tools(tools))
        arm = Arm("base", None)
        snap = arm.ctrl.freeze()
        assert not arm.context(snap, "unused")
        trials = [Trial(f, arm, snap, x, 0, f"eval-{seed}-{k}-{j}") for j, x in enumerate(tests)]
        groups.append((k, key, arm, snap, trials))
    interact(net, [trial.turn for *_, trials in groups for trial in trials])
    result = []
    for k, key, arm, snap, trials in groups:
        assert snap.complete_state_hash == arm.ctrl.freeze().complete_state_hash
        rows = [trial.score() for trial in trials]
        report = build_evaluation_report([dict(family_id=key, source_id=ds.family(key)["source_id"],
            checkpoint=0, acquisition_count=0, reference_atoms=ds.reference_atoms(key),
            observed_reference_atom_ids=[], artifact_snapshot=SNAP, tests=rows,
            infrastructure_errors=[])])
        write(REC / f"eval-{seed}-{k}-report.json.gz", report)
        correct = [len(r["correct_atom_ids"]) for r in rows]
        total = [len(r["applicable_atom_ids"]) for r in rows]
        assert abs(report["pooled"]["fsr"] - sum(a == b for a, b in zip(correct, total)) / 5) < 1e-8
        assert abs(report["pooled"]["amr"] - sum(correct) / sum(total)) < 1e-8
        result.append(dict(k=k, correct=correct, total=total, stops=[t.turn.reason for t in trials],
                           calls=[t.turn.ncalls for t in trials]))
    checkpoint(net, "initial", f"initial-{seed}", result)


def judge(net, start, chunk):
    # Keep the request text, serialized solver transcript, stop condition and judgment schema.
    # The source model's predictions and the actual outcomes are only joined by export.py.
    requests = [(ASSESS, js(dict(request=visible[0]["content"], trace=js(visible), stop=stop)))
                for _, visible, stop in chunk]
    predictions = net.structured("assessment", requests, JUDGE, 160)
    assert len(predictions) == len(requests)
    assert all(v["outcome"] in ("success", "failure") for v in predictions)
    write(REC / f"judge-{start:03d}.json.gz", predictions)
    flags = [[k, v["outcome"] == "success"] for (k, _, _), v in zip(chunk, predictions, strict=True)]
    checkpoint(net, "judgment", f"judge-{start:03d}", flags)


@torch.inference_mode()
def main():
    torch.manual_seed(300)
    torch.set_num_threads(4)
    assert not (OUT / "done0.json").exists()
    assert (H / "origin").is_file()
    ds = Dataset(REF / "input")
    cohort = read(REF / "cohort.json")
    assert SEEDS == [11, 23, 37] and len(cohort) == 9
    assert sorted(c["family"] for c in cohort) == ds.family_ids()
    inbox = read(H / "inputs.gz")
    assert len(inbox) == 792
    net = Local()
    before = True
    for seed in SEEDS:
        path = OUT / f"initial-{seed}.json"
        if path.exists():
            assert before
            net.meters = read(path)["meters"]
        else:
            before = False
            solve(net, ds, cohort, seed)
    for start in range(0, len(inbox), 36):
        path = OUT / f"judge-{start:03d}.json"
        if path.exists():
            assert before
            net.meters = read(path)["meters"]
        else:
            before = False
            judge(net, start, inbox[start:start+36])
    assert len(list(REC.glob("eval-*-report.json.gz"))) == 27
    assert len(list(REC.glob("eval-*.json.gz"))) == 162
    assert len(list(OUT.glob("judge-*.json"))) == 22
    done = dict(initial=135, reports=27, judgments=len(inbox), meters=net.meters,
                peak_allocated=torch.cuda.max_memory_allocated(), utc=int(time.time()))
    write(OUT / "done0.json", done)
    print(json.dumps(done), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
