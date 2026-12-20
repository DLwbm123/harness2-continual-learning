"""Offline scorer check on acquisition references only. This module is never imported by the learner."""
import sys
from pathlib import Path

def audit(runtime):
    sys.path.insert(0,str(Path(runtime).resolve()))
    from evobench.runner import Dataset, run_episode
    ds=Dataset(Path(runtime)/'input')
    fam,=ds.family_ids()
    tools=ds.tools(fam)
    observed=0
    supported=0
    class Replay:
        def solve(self,q,menu,apply,**kw):
            for step in self.trace:
                apply(step['tool_id'],step['arguments'])
            return {'declared_complete':True}
    for instance in ds.instances(fam,'acquisition'):
        actor=Replay()
        actor.trace=instance['expected_tool_calls']
        _,score=run_episode(agent=actor,instance=instance,tools=tools,checkpoint=0,snapshot={})
        assert not score['infrastructure_errors'] and not score.get('agent_exception')
        observed+=int(score['status']=='completed' and all(
            r['correct'] for r in score['atom_scores'] if r['applicable']))
        supported+=int(len(actor.trace)<18 and all(c['arguments']=={} and
            any(t['tool_id']==c['tool_id'] for t in tools) for c in actor.trace))
    print(dict(acquisition_reference_success=observed,representable=supported))
    assert observed==supported==28

if __name__=='__main__':
    audit(sys.argv[1])
