"""Lock the two learned components, then run matched retail episodes with isolated worlds."""
import shutil
import torch
from device import HERE, OUT, PRIVATE, read, write, event
from opening import opening
from lessons import PREV, PAIR, SEED, collect
from revision import evolve
from adaptation import audit
from consolidate import Study


def prepare(runner,tree,where):
    """Load only stage-zero fit features for the slow update. Never query an evaluation trajectory."""
    status=read(OUT/'done0.json')
    rows,bank=collect(runner,tree,where)
    assert len(rows)==status['positions'] and len(bank)==status['cases']
    banked=PRIVATE/'weights.pt'
    directions=OUT/'learning.json'
    if not banked.exists():
        study=Study(rows,tree)
        weights,ordered,summary=study.solve()
        assert set(ordered) <= set(runner.groups['simple']['fit'])
        write(directions,summary)
        temp=banked.with_suffix('.part')
        torch.save(dict(parameters=weights,selected=ordered),temp)
        temp.replace(banked)
    package=torch.load(banked,map_location='cpu',weights_only=True)
    weights=package['parameters']
    ordered=package['selected']
    summary=read(directions)
    event('fit',positions=summary['positions'],groups=len(weights),chosen=len(ordered),
          parameters=summary['parameters'],screened=len(summary['directions']),kept=summary['accepted'])
    check=audit(runner.engine,weights,runner)
    write(OUT/'isolation.json',check)
    event('isolation',**check)
    lock=PRIVATE/'deployment.json'
    if not lock.exists():
        origin=PREV/'record/episodes'/SEED
        local=PRIVATE/'episodes'/SEED
        local.mkdir(parents=True,exist_ok=True)
        # Share only the complex fit traces with the optimizer, never the previous evaluation directory.
        for i in runner.groups["complex"]["fit"]:
            for extension in ('.json','.trace'):
                if not (local/(i+extension)).exists():
                    shutil.copyfile(origin/(i+extension),local/(i+extension))
        seed=read(origin/'workflow.spec')
        flows={SEED:seed}
        signature=("Preserve the useful objectives of the current workflow. The following instructions "
                   "summarize old training experience selected for retention and new learning. "
                   "Transfer them only when their evidence conditions are met. Ensure a check that needs "
                   "specific evidence occurs when the information is actually available. "
                   "Discard details incompatible with policy. Treat these as suggestions:\n"+
                   "\n".join(bank[i] for i in ordered))
        assert runner.engine.handle is None and runner.starts is None
        selected=evolve(runner,'p',SEED,flows,signature)
        flow=flows[selected]
        write(lock,dict(origin=selected,workflow=flow))
        write(OUT/'fast.json',dict(chosen=selected,node_count=len(flow['nodes']),
                    core_changed=flow['core']!=seed['core'],old_nodes=sum(x in seed['nodes'] for x in flow['nodes']),
                    same_as_seed=flow==seed))
    frozen=read(lock)
    event('locked',**read(OUT/'fast.json'))
    return frozen['workflow'],weights


def reported(path,rows,ids,routes):
    assert [x['id'] for x in rows]==ids and set(routes)==set(ids)
    assert all(x['ok']==int(x['db']==1 and x['nl']!=0) for x in rows)
    saved=dict(rows=rows,route=routes)
    write(path,saved)
    event('observed',block=path.stem,n=len(ids),correct=sum(r['ok'] for r in rows))
    return saved


def stats(e,name):
    saved=OUT/'effects.json'
    counts=read(saved) if saved.exists() else {}
    counts[name]=dict(e.stats)
    write(saved,counts)
    event('readout',block=name,points=e.stats['branch_positions'],flips=e.stats['argmax_flips'])
    e.stats.clear()


def free(r,flow,group):
    tag='natural-'+group
    file=OUT/(tag+'.json')
    if file.exists():
        return read(file)
    ids=r.groups[group]['eval']
    r.starts=None
    rows=r.batch('n',flow,ids,tag)
    stats(r.engine,tag)
    return reported(file,rows,ids,{i:'natural' for i in ids})


def fixed(r,flow,group,natural=None):
    """Early conversations are identical by construction. Reuse exact existing openings once."""
    joint=natural is not None
    tag=('joint-' if joint else 'fast-')+group
    file=OUT/(tag+'.json')
    if file.exists():
        return read(file)
    parent=read(PREV/'output'/('seed-'+group+'.json'))
    ids=r.groups[group]['eval']
    assert parent['state']==SEED and [a['id'] for a in parent['rows']]==ids
    if joint:
        assert [b['id'] for b in natural['rows']]==ids
    starts,used,routes={},{},{}
    for j,ref in enumerate(parent['rows']):
        i=ref['id']
        s=opening(PREV,SEED,i)
        if not ref['calls'].get('agent_response',0):
            assert ref['end']=='user_stop' and ref['turns']==2
            used[i]=ref
            routes[i]='early'
        elif joint and opening(HERE,'n',i)==s:
            used[i]=natural['rows'][j]
            routes[i]='exact'
        else:
            starts[i]=s
            routes[i]='replay'
    event('fixed',block=tag,fresh=len(starts),total=len(ids))
    state='j' if joint else 'f'
    if starts:
        r.starts=starts
        for row in r.batch(state,flow,list(starts),tag):
            i=row['id']
            assert opening(HERE,state,i)==starts[i] and row['calls'].get('agent_response',0)
            used[i]=row
        r.starts=None
    if joint:
        stats(r.engine,tag)
    return reported(file,[used[i] for i in ids],ids,routes)


def fast_control(r,flow,group,weights):
    assert r.engine.handle is None
    primary=read(OUT/('joint-'+group+'.json'))
    same=None
    if not weights:
        same='joint'
        rows=primary['rows']
    else:
        for name,source in [('seed',PREV),('vanilla',PAIR),('protected',PAIR)]:
            # Check equality only after the fast and slow components have both been locked.
            state=read(PREV/'output'/(name+'-'+group+'.json'))['state']
            if read(PREV/'record/episodes'/state/'workflow.spec')==flow:
                rows=read(source/'output'/(name+'-'+group+'.json'))['rows']
                same=name
                break
    if same is None:
        fixed(r,flow,group)
    else:
        ids=r.groups[group]['eval']
        reported(OUT/('fast-'+group+'.json'),rows,ids,{i:same for i in ids})


def compare(r,tree,where):
    flow,weights=prepare(r,tree,where)
    r.engine.install(weights)
    try:
        for group in ['complex','simple']:
            original=free(r,flow,group)
            fixed(r,flow,group,original)
    finally:
        r.engine.clear()
    event('primary_complete')
    for group in ['complex','simple']:
        fast_control(r,flow,group,weights)
    write(OUT/'done1.json',dict(complete=True))
