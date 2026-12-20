"""Offline audit only. No learned state, feedback channel, or test reference replay."""
import collections
from itertools import combinations
import json
import re
import statistics
import sys
from pathlib import Path


def size(row):
    return sum(row[name + '_count'] for name in ('operation','decision','edge'))


def bucket(n):
    return next((i for i,(lo,hi) in enumerate([(14,36),(37,63),(68,587)]) if lo<=n<=hi), -1)


class Stub:
    def __init__(self, steps):
        self.steps = steps

    def solve(self, q, tools, apply, **kw):
        for call in self.steps:
            assert apply(call['tool_id'],call['arguments'])['success']
        return {'declared_complete':True}


def audit(v1, runtime, old):
    sys.path.insert(0,str(runtime))
    from evobench.runner import Dataset, run_episode
    ds = Dataset(v1)
    rows = [ds.family(k) for k in ds.family_ids()]
    assert len(rows) == 115
    for r in rows:
        core = [a for a in ds.reference_atoms(r['family_id']) if not a['derived']]
        assert size(r)==len(core)==len(r['workflow']['knowledge_atoms'])
    counts = collections.Counter(bucket(size(r)) for r in rows)
    def compatible(g, n, a, t):
        pool = [r for r in rows if r['source_id']==g]
        def eq(q):
            return (sum(r['acquisition_instance_count'] for r in q)==a and
                    sum(r['test_instance_count'] for r in q)==t)
        x = [q for q in combinations(pool,n) if eq(q)]
        y = [q for q in x if all(r['acquisition_instance_count']<=540 and
                                 r['test_instance_count']<=270 for r in q)]
        return dict(matched_budgets=len(x),with_family_maxima=len(y))
    info = dict(public_graph_counts=[counts[i] for i in (0,1,2,-1)],
                graph_size_14=sum(size(r)==14 for r in rows),
                graph_size_587_budgets=[[r['acquisition_instance_count'],r['test_instance_count']]
                                       for r in rows if size(r)==587],
                table12_whole_family_matches=dict(tau=compatible('tau3_bench',4,272,130),
                                                   sop=compatible('sopbench',4,1476,738)))
    assert len(old)==9
    details = []
    trials = []
    for prior in old:
        fam = prior['family']
        meta = ds.family(fam)
        n = size(meta)
        tools = ds.tools(fam)
        learn = ds.instances(fam,'acquisition')
        tests = ds.instances(fam,'test')
        assert (len(learn),len(tests))==(prior['train'],prior['test'])
        record = []
        groups = collections.defaultdict(set)
        for x in learn:
            seq = x['expected_tool_calls']
            msg = re.sub(r'req_[a-zA-Z0-9]+','<id>',x['initial_message'])
            groups[msg].add(tuple(sorted(t['tool_id'] for t in seq)))
            scores = []
            for steps in (seq,seq[:-1]):
                _,result=run_episode(agent=Stub(steps),instance=x,tools=tools,checkpoint=0,snapshot={})
                assert not result['infrastructure_errors'] and not result.get('agent_exception')
                marks = [a for a in result['atom_scores'] if a['applicable']]
                scores.append(sum(bool(a['correct']) for a in marks)/len(marks))
            record.append((1-1/len(seq),*scores))
        trials.extend(record)
        # No reference solution executed on any held-out instance. Counts only.
        for x in tests:
            assert set(x["activated_operations"]) == {q["tool_id"].split("::",1)[0] for q in x["expected_tool_calls"]}
        caps = [len(set(x['reference_atoms']) & set(x['activated_operations']))/len(set(x['reference_atoms'])) for x in tests]
        details.append(dict(family=fam,graph=n,expanded=meta['reference_atom_count'],
                            previous_bucket=prior['level'],paper_bucket=bucket(n),
                            learning=len(record),test_count=len(tests),
                            multiple_paths_same_template=sum(len(h)>1 for h in groups.values()),
                            templates=len(groups),max_op_share=max(caps),
                            missing_last_amr=statistics.mean(a[2] for a in record)))
    info.update(families=details,acquisition=len(trials),full_pass=sum(z[1]==1 for z in trials),
                missing_last_pass=sum(z[2]==1 for z in trials),
                kept_call_fraction=statistics.mean(z[0] for z in trials),
                missing_last_amr=statistics.mean(z[2] for z in trials),
                max_op_share=max(row['max_op_share'] for row in details))
    return info


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2]),
                           json.loads(Path(sys.argv[3]).read_text())),indent=2))
