"""Official per-episode replay and metrics. Scoring never enters Player.acquire."""
import json, os, time
from pathlib import Path
import torch
from evobench.runner import Dataset, stable_order, checkpoint_values, run_episode
from evobench.evaluation.report import build_evaluation_report
from player import Player, Policy

H=Path(__file__).resolve().parent
OUT=H/'output'
REC=H/'record'
FAMILY='wf_after_skill_refactoring'
ARMS=['base','memory','joint']
SNAP={'inspection_status':'uninspectable','claims':[]}

def save(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,allow_nan=False,ensure_ascii=False))
    tmp.replace(p)

def progress(**row):
    print(json.dumps(dict(utc=int(time.time()),**row)),flush=True)

def play(agent,inst,tools):
    trajectory,score=run_episode(agent=agent,instance=inst,tools=tools,
                                 checkpoint=agent.n,snapshot=SNAP)
    if score.get('agent_exception') or score.get('infrastructure_errors'):
        save(REC/'failure.json',score)
        raise RuntimeError(str(score.get('agent_exception') or score['infrastructure_errors'])[:380])
    return trajectory,score

def evaluate(agent,ds,tools,tests,checkpoint,order):
    snap=agent.control.freeze()
    matrix=agent.matrix.clone()
    tag=f'{checkpoint:03d}-{agent.arm}'
    # No test episode has persistent state. Each view gets the same frozen controller.
    rows=[]
    trace=[]
    for i,inst in enumerate(tests):
        view=Player(agent.policy,agent.arm)
        view.n=agent.n
        view.control=agent.control
        view.factors=agent.factors
        tr,score=play(view,inst,tools)
        app={r['atom_id'] for r in score['atom_scores'] if r['applicable'] is True}
        correct={r['atom_id'] for r in score['atom_scores'] if r['applicable'] is True and r['correct'] is True}
        assert app
        rows.append(dict(instance_id=inst['instance_id'],applicable_atom_ids=sorted(app),correct_atom_ids=sorted(correct)))
        trace.append(dict(id=i,ok=int(app==correct),correct=len(correct),total=len(app),**view.last))
        save(REC/(tag+'-'+str(i)+'.json'),dict(trajectory=tr,score=score))
    assert agent.control.freeze().complete_state_hash==snap.complete_state_hash
    assert torch.equal(agent.matrix,matrix) and len(rows)==14
    cell=dict(family_id=FAMILY,source_id=ds.family(FAMILY)['source_id'],checkpoint=checkpoint,
              acquisition_count=agent.n,reference_atoms=ds.reference_atoms(FAMILY),
              observed_reference_atom_ids=sorted(order),artifact_snapshot=SNAP,
              tests=rows,infrastructure_errors=[])
    report=build_evaluation_report([cell])
    save(REC/(tag+'-report.json'),report)
    m=report['pooled']
    result=dict(arm=agent.arm,checkpoint=checkpoint,n=agent.n,fsr=m['fsr'],amr=m['amr'],
                wins=sum(x['ok'] for x in trace),changes=sum(x['flips'] for x in trace),
                calls=agent.policy.calls,elapsed=time.time()-T0)
    assert abs(m['fsr']-result['wins']/14)<1e-8
    assert abs(m['amr']-sum(x['correct'] for x in trace)/sum(x['total'] for x in trace))<1e-8
    save(OUT/(tag+'.json'),dict(summary=result,items=trace))
    progress(**result)
    return trace

@torch.inference_mode()
def main():
    torch.manual_seed(300)
    torch.set_num_threads(4)
    ds=Dataset(H/'input')
    assert ds.family_ids()==[FAMILY]
    a,b=[stable_order(ds.instances(FAMILY,k),FAMILY,0) for k in ['acquisition','test']]
    assert len(a)==28 and len(b)==14 and len({x['instance_id'] for x in a+b})==42
    tools=ds.tools(FAMILY)
    net=Policy()
    agents=[Player(net,arm) for arm in ARMS]
    snapshots=[]
    for pct,n in checkpoint_values(len(a),'five'):
        observed={v for inst in a[:n] for v in inst['reference_atoms']}
        for agent in agents:
            while agent.n<n:
                item=a[agent.n]
                trajectory,score=play(agent,item,tools)
                info=agent.acquire()
                tag=f'train-{agent.arm}-{agent.n:02d}'
                save(REC/(tag+'.json'),dict(trajectory=trajectory,score=score))
                if info is not None:
                    save(OUT/(tag+'.json'),info)
                    torch.save(agent.factors,REC/(tag+'.pt'))
                    progress(n=n,rank=info['rank'],used=sum(s['used'] for s in info['directions']))
            assert agent.n==n
            snapshots.append(evaluate(agent,ds,tools,b,pct,observed))
        assert snapshots[0]==snapshots[1]==snapshots[2]
        assert all(snapshots[0]==base for base in snapshots[::3])
    save(OUT/'done0.json',dict(cells=len(snapshots),episodes=294,queries=net.calls,tokens=net.tokens,
                              peak_allocated=torch.cuda.max_memory_allocated(),wall=time.time()-T0))
    progress(complete=True)

if __name__=='__main__':
    T0=time.time()
    main()
