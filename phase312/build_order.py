"""Replicate the training effect with a fresh sampling seed in two orders."""
from pathlib import Path
import sys

def edit(src,edits):
    for k,v in edits:
        if src.count(k)!=1:raise ValueError(k)
        src=src.replace(k,v,1)
    return src

def runner(src):
    return edit((src/'run.py').read_text(),[
        ("arms={'5':['A','P'],'7':['D','M']}[slot]","arms={'5':['D','C'],'7':['A','E']}[slot]"),
        ("seed=30941","seed=31241"),
        ("        fam=stage%6","""        fam=5-(stage%6) if arm in ('C','E') else stage%6
        canonical=(stage//6)*6+fam
        policy_key='A' if arm in ('A','C') else 'D'"""),
        ("report=play(agent,sim,bank,tasks,arm,stage,True,batch)",
         "report=play(agent,sim,bank,tasks,policy_key,canonical,True,batch)"),
        ("emit(runlog,stage=stage,batch=batch,arm=arm","emit(runlog,stage=stage,family=fam,batch=batch,arm=arm"),
        ("f'{arm}.block{stage:02}'","f'{arm}.block{canonical:02}'"),
        ("        message('audit',key,len(rows),len(tasks),'success',sum(t['win'] for t in rows))",
         """        if key.startswith('extra'):
            message('audit',key,len(rows),len(tasks))
        else:
            message('audit',key,len(rows),len(tasks),'success',sum(t['win'] for t in rows))"""),
        ("    audit(agent,sim,dev,arm+'.final')","""    audit(agent,sim,dev,arm+'.final')
    audit(agent,sim,extra,'extra.new'+arm)"""),
        ("def main():","""fresh=json.load(open('reserve.json'))
extra=[(fresh[f][j],f'{f}/extra/{j}') for j in range(24) for f in range(6)]

def assess_prior(agent,sim):
    # No task examples, optimizer state, outcomes or bank are transferred.
    key='extra.base'+slot
    if not (out/(key+'.json')).exists():
        agent.reset()
        audit(agent,sim,extra[:80] if slot=='5' else extra[80:],key)
    for a in ('AP' if slot=='5' else 'DM'):
        label='extra.prior'+a
        if (out/(label+'.json')).exists():continue
        agent.reset()
        record=torch.load(Path('previous')/(a+'.pt'),map_location='cpu',weights_only=True)
        assert record['arm']==a and record['next_stage']==12
        with torch.no_grad():
            for p,q in zip(agent.params,record['params'],strict=True):
                assert q.shape==p.shape and torch.isfinite(q).all()
                p.copy_(q)
        del record
        audit(agent,sim,extra,label)
    agent.reset()
    assert all(torch.equal(p,q) for p,q in zip(agent.params,agent.initial,strict=True))
    assert not agent.opt.state

def main():"""),
        ("        for arm in arms:iteration(agent,sim,arm)",
         """        assess_prior(agent,sim)
        for arm in arms:iteration(agent,sim,arm)"""),
    ])

def build(src,dst):
    files={n:(src/n).read_text() for n in ('agent.py','world.py','cohort.py','events.py','policy.py','check.py')}
    files['run.py']=runner(src)
    for name,text in files.items():
        compile(text,name,'exec')
        p=dst/name
        if p.exists():
            assert p.read_text()==text
        else:
            with p.open('x') as f:f.write(text)
if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
