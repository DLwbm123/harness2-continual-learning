"""Check difficulty and simulator effects without rewriting the primary outcomes."""
from pathlib import Path
from collections import Counter
import statistics
import json
from score import ROOT, STATES, paired, read, summarize


def split_check(root, source):
    split=json.loads((source/"split_tasks.json").read_text())
    tasks={t["id"]:t for t in json.loads((source/"tasks.json").read_text())}
    labels=read(root,"labels")
    alloc=read(root,"allocation")
    assert set(tasks)==set(labels)==set(split["base"])
    summary={}
    for key in ("simple","complex"):
        group=alloc[key]
        train=[i for i in split["train"] if labels[i]==key]
        test=[i for i in split["test"] if labels[i]==key]
        pool=group["fit"]+group["val"]
        assert test==group["test"] and train[:len(pool)]==pool and not set(test)&set(pool)
        assert group["eval"]==(train if key=="simple" else train[len(pool):])+test
        rows=[tasks[i] for i in train+test]
        criteria=[x["evaluation_criteria"] for x in rows]
        summary[key]=dict(train=len(train),test=len(test),
            mean_actions=statistics.mean(len(c["actions"] or []) for c in criteria),
            mean_nl=statistics.mean(len(c.get("nl_assertions") or []) for c in criteria),
            mean_request_words=statistics.mean(len(x["user_scenario"]["instructions"]["reason_for_call"].split())
                                               for x in rows))
    return summary


def before_agent(x):
    return x["calls"].get("agent_response",0)==0


def diagnose(root=ROOT):
    analysis={}
    for key in ("simple","complex"):
        data={k:read(root,k+"-"+key)["rows"] for k in STATES}
        assert all([x["id"] for x in d]==[x["id"] for x in data["seed"]] for d in data.values())
        # Post hoc sensitivity. Never replace the full denominator with this one.
        pre=[{x["id"] for x in d if before_agent(x)} for d in data.values()]
        union=set.union(*pre)
        shared=set.intersection(*pre)
        subset={k:[x for x in d if x["id"] not in union] for k,d in data.items()}
        analysis[key]=dict(
            no_agent_turn_by_state={k:len(s) for k,s in zip(STATES,pre)},
            no_agent_turn_in_all=len(shared), no_agent_turn_in_any=len(union),
            no_agent_turn_wins={k:sum(x["ok"] for x in d if before_agent(x)) for k,d in data.items()},
            identical_excluded_ids=union==shared,
            on_common_active={k:summarize(d) for k,d in subset.items()},
            active_delta={k:paired(subset["seed"],subset[k]) for k in ("vanilla","protected")},
            tool_failures={k:sum(x["errors"]>0 for x in d) for k,d in data.items()},
            unparsed_marker={k:sum(x["malformed"]>0 for x in d) for k,d in data.items()},
            database_delta={k:paired([dict(x,ok=int(x["db"]==1)) for x in data["seed"]],
                                     [dict(x,ok=int(x["db"]==1)) for x in data[k]])
                            for k in ("vanilla","protected")})
    return analysis


if __name__=="__main__":
    out=diagnose()
    (ROOT/"diagnostics.json").write_text(json.dumps(out,indent=2)+"\n")
    for k,v in out.items():
        print(k,v["no_agent_turn_by_state"],v["no_agent_turn_in_all"])
