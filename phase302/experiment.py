"""Single-family, three-order native tool execution. Only the runner sees scoring information."""
import copy,gzip,json,time
from pathlib import Path
import torch
from evobench.runner import Dataset,stable_order,checkpoint_values
from evobench.session import EpisodeSession,visible_task,visible_tools
from evobench.execution.trajectory import replay_trajectory
from evobench.evaluation.report import build_evaluation_report
from actor import Agent,Turn,opening,run_turns
from model import Policy,FrozenEncoder
from analysis import compare

H=Path(__file__).resolve().parent
OUT=H/'output'
REC=H/'record'
FAMILY='wf_after_skill_refactoring'
ARMS=['base','memory','joint']
ORDERS=[11,23,37]
SNAP={'inspection_status':'uninspectable','claims':[]}
T0=time.time()

def save(p,v):
    tmp=p.with_suffix('.tmp')
    buf=json.dumps(v,allow_nan=False,ensure_ascii=False).encode()
    tmp.write_bytes(gzip.compress(buf,compresslevel=2) if p.suffix=='.gz' else buf)
    tmp.replace(p)

def progress(**row):
    print(json.dumps(dict(utc=int(time.time()),**row)),flush=True)

def template_check(items,enc):
    # Training descriptions only. No feedback into the model or the retrieval rule.
    import re
    from collections import Counter
    from evobench.methods.controls import VisibleEpisode
    result=[]
    for seed in ORDERS:
        ctrl=Agent('memory',enc).store
        seen={}
        hit=total=expected=0
        for j,item in enumerate(stable_order(items,FAMILY,seed),1):
            query=opening(visible_task(item))
            template=re.sub(r'req_[a-z0-9]+','[ID]',query)
            picked=ctrl.context_for(ctrl.freeze(),query)['retrieved_episode_ids']
            assert len(picked)==min(3,len(seen))
            if picked:
                hit+=sum(seen[k]==template for k in picked)
                expected+=len(picked)*sum(t==template for t in seen.values())/len(seen)
                total+=len(picked)
            key=item['instance_id']
            ctrl.acquire(VisibleEpisode(key,j,query,'trace'))
            seen[key]=template
        result.append(dict(seed=seed,slots=total,same=hit,random_expectation=expected,
                           template_counts=sorted(Counter(seen.values()).values())))
    save(OUT/'retrieval.json',result)
    progress(retrieval=result)

def play(agent,items,tools,net,tag,learning):
    assert not learning or len(items)==1
    sessions=[EpisodeSession(item,tools,agent.n) for item in items]
    turns=[Turn(item['instance_id'],opening(visible_task(item)),visible_tools(tools),s.call_tool,
                agent,learning,net) for item,s in zip(items,sessions,strict=True)]
    run_turns(turns,agent,net)
    # Finalize any update before constructing the verifier result.
    if learning:
        info=agent.update(turns[0])
        if info is not None:
            save(OUT/(tag+'.json'),info)
            progress(block=tag,rank=info['rank'],used=sum(x['used'] for x in info['directions']))
    rows=[]
    for j,(item,t,s) in enumerate(zip(items,turns,sessions,strict=True)):
        tr=s.trajectory(declared_complete=t.complete,artifact_snapshot=SNAP,error=None)
        score=replay_trajectory(instance=item,tools=tools,trajectory=tr)
        save(REC/(tag+'-'+str(j)+'.json.gz'),dict(trajectory=tr,score=score,visible=t.transcript,
                                                   reason=t.reason,steps=t.steps))
        if score.get('agent_exception') or score.get('infrastructure_errors'):
            raise RuntimeError('invalid episode '+tag)
        app={r['atom_id'] for r in score['atom_scores'] if r['applicable'] is True}
        yes={r['atom_id'] for r in score['atom_scores'] if r['applicable'] is True and r['correct'] is True}
        assert app and len(s.events)==t.ncalls
        rows.append(dict(instance_id=item['instance_id'],applicable_atom_ids=sorted(app),
                         correct_atom_ids=sorted(yes)))
    return rows,turns

def evaluate(agent,ds,tools,tests,net,seed,pct,observed,canonical):
    tag=f'{seed}-{pct:03d}-{agent.arm}'
    snap=agent.store.freeze()
    view=copy.copy(agent)
    flips=net.flips
    rows,turns=play(view,tests,tools,net,tag,False)
    assert len(rows)==14 and agent.store.freeze().complete_state_hash==snap.complete_state_hash
    cell=dict(family_id=FAMILY,source_id=ds.family(FAMILY)['source_id'],checkpoint=pct,
              acquisition_count=agent.n,reference_atoms=ds.reference_atoms(FAMILY),
              observed_reference_atom_ids=sorted(observed),artifact_snapshot=SNAP,
              tests=rows,infrastructure_errors=[])
    report=build_evaluation_report([cell])
    save(REC/(tag+'-report.json.gz'),report)
    order=sorted(range(len(rows)),key=lambda i:canonical[rows[i]['instance_id']])
    ordered=[rows[i] for i in order]
    correct=[len(r['correct_atom_ids']) for r in ordered]
    applicable=[len(r['applicable_atom_ids']) for r in ordered]
    full=[int(a==b) for a,b in zip(correct,applicable)]
    m=report['pooled']
    assert abs(m['fsr']-sum(full)/14)<1e-8
    assert abs(m['amr']-sum(correct)/sum(applicable))<1e-8
    amr=sum(a/b for a,b in zip(correct,applicable))/14
    result=dict(seed=seed,arm=agent.arm,checkpoint=pct,n=agent.n,fsr=m['fsr'],amr=amr,
                pooled=m['amr'],wins=sum(full),flips=net.flips-flips,
                correct=correct,applicable=applicable,full=full,
                tools=[turns[i].ncalls for i in order],stop=[turns[i].reason for i in order])
    save(OUT/(tag+'.json'),result)
    progress(cell=tag,wins=sum(full),amr=round(amr,6),pooled=round(m['amr'],6),
             correct=sum(correct),tools=sum(result['tools']),stops=result['stop'].count('answer'),
             flips=result['flips'],generated=net.generated,probes=net.probes,wall=round(time.time()-T0))
    return result

def snapshot(agents,cursor,net):
    # Only this job's own numeric data and the training controls. No test output.
    state=[]
    for a in agents:
        slow=None
        if a.slow:
            slow=(a.slow.log,a.slow.previous,
                  None if a.slow.weights is None else tuple(x.cpu() for x in a.slow.weights))
        state.append((a.n,a.store.get_state(),slow))
    counters={k:getattr(net,k) for k in ['generated','prefilled','queries','probes','flips','peak_length']}
    torch.save((cursor,state,counters),REC/'next.tmp')
    (REC/'next.tmp').replace(REC/'next.pt')

def restore(agents,state):
    for a,(n,data,slow) in zip(agents,state,strict=True):
        a.n=n
        a.store.set_state(data)
        if slow is not None:
            a.slow.log,a.slow.previous,weights=slow
            if weights is not None:
                a.slow.weights=tuple(x.cuda() for x in weights)

@torch.inference_mode()
def main():
    torch.manual_seed(300)
    torch.set_num_threads(4)
    ds=Dataset(H/'input')
    assert ds.family_ids()==[FAMILY] and (H/'ready').exists()
    a,b=[ds.instances(FAMILY,k) for k in ['acquisition','test']]
    assert len(a)==28 and len(b)==14 and len({x['instance_id'] for x in a+b})==42
    tools=ds.tools(FAMILY)
    canonical={x['instance_id']:j for j,x in enumerate(stable_order(b,FAMILY,0))}
    enc=FrozenEncoder(H/'assets',[opening(visible_task(x)) for x in a+b])
    torch.cuda.empty_cache()
    template_check(a,enc)
    net=Policy()
    cursor=0
    if (REC/'next.pt').exists():
        cursor,state,counters=torch.load(REC/'next.pt',map_location='cpu',weights_only=True)
        for k,v in counters.items():setattr(net,k,v)
        progress(resume=cursor)
    cells=[]
    for seed in ORDERS:
        agents=[Agent(arm,enc) for arm in ARMS]
        train=stable_order(a,FAMILY,seed)
        tests=stable_order(b,FAMILY,seed)
        for pct,n in checkpoint_values(len(a),'five'):
            observed={v for inst in train[:n] for v in inst['reference_atoms']}
            for agent in agents:
                if len(cells)<cursor:
                    cells.append(json.loads((OUT/f'{seed}-{pct:03d}-{agent.arm}.json').read_text()))
                    continue
                if len(cells)==cursor and cursor%15:
                    restore(agents,state)
                while agent.n<n:
                    tag=f'train-{seed}-{agent.arm}-{agent.n+1:02d}'
                    play(agent,[train[agent.n]],tools,net,tag,True)
                assert agent.n==n
                cells.append(evaluate(agent,ds,tools,tests,net,seed,pct,observed,canonical))
                snapshot(agents,len(cells),net)
    assert len(cells)==45
    save(OUT/'comparison.json',compare(cells))
    save(OUT/'done0.json',dict(cells=len(cells),episodes=882,queries=net.queries,
          prompt_tokens=net.prefilled,generated_tokens=net.generated,probes=net.probes,
          flips=net.flips,peak_length=net.peak_length,
          peak_allocated=torch.cuda.max_memory_allocated(),last_attempt_wall=time.time()-T0))
    progress(complete=True)

if __name__=='__main__':
    main()
