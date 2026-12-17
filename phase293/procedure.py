"""Train/validation-only selection, with the evaluation observer walled off from revision."""
from collections import Counter
from device import OUT, PRIVATE, event, read, write
from revision import BASE, evolve, anchors
from interactions import Runner


def observe(runner, flows, name, state):
    for key in ("simple","complex"):
        ids = runner.groups[key]["eval"]
        rows = runner.batch(state, flows[state], ids, name+"-"+key)
        test = [x for x in rows if x["id"] in runner.groups[key]["test"]]
        event("observed", model=name, state=state, group=key, correct=sum(r["ok"] for r in rows), n=len(rows),
              official_test_ok=sum(r["ok"] for r in test), official_test_n=len(test),
              ends=dict(Counter(r["end"] for r in rows)))
        write(OUT / (name+"-"+key+".json"),dict(state=state, rows=rows))


def run(engine, groups):
    r = Runner(engine,groups)
    flows = {"raw":BASE}
    seed = evolve(r,"s","raw",flows)
    observe(r,flows,"seed",seed)
    signature = anchors(r,flows[seed])
    simple_fit = set(groups["simple"]["fit"]+groups["simple"]["val"])
    complex_fit = set(groups["complex"]["fit"]+groups["complex"]["val"])
    assert not simple_fit & complex_fit and not complex_fit & set(groups["complex"]["eval"])
    assert not simple_fit & set(groups["simple"]["test"])
    for branch, label in (("v","vanilla"), ("p","protected")):
        chosen = evolve(r,branch,seed,flows,signature if branch=="p" else "")
        observe(r,flows,label,chosen)
    observe(r,flows,"raw","raw")
    write(PRIVATE / "flows.json",flows)
    write(OUT / "done1.json", dict(complete=True, n_states=len(flows), primary=seed))
