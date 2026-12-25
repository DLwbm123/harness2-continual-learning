"""Apply only the new training protocol to an independent copy of the corrected runner."""
from pathlib import Path
import sys
def edit(src,edits):
    for old,new in edits:
        if src.count(old)!=1:raise ValueError(f'cannot locate {old}')
        src=src.replace(old,new,1)
    return src

def runner(src):
    return edit((src/'run.py').read_text(),[
        ('from agent import Agent,Bank','from policy import Agent,Bank'),
        ("arms={'5':['A','R'],'7':['S','H']}[slot]","arms={'5':['A','P'],'7':['D','M']}[slot]"),
        ('        fam=stage%6',"""        fam=stage%6
        if stage==6:
            # The previous cycle has finished. No new examples have yet been shown.
            for z in range(6):
                audit(agent,sim,[task(z,'probe',k) for k in range(6)],f'{arm}.cycle{z:02}')"""),
        ("        observe(state,obs,0)", """        state['guided']=bool(train and j%G>=2)
        state['permutation_seed']=310000+stage*100000+batch*10000+j*100
        observe(state,obs,0)"""),
        ('    bank.finish(states,rewards)','    if batch==2:bank.commit()'),
        ('axis=bank.u is not None','axis=False'),
        ("""        bank.example=record['example']
        bank.u,bank.random_axis=record['u'],record['random']
        bank.seed.set_state(record['rng'].cpu())""","""        bank.load(record['bank'])"""),
        ("""optimizer=agent.opt.state_dict(),example=bank.example,u=bank.u,random=bank.random_axis,
                  rng=bank.seed.get_state(),tokens=agent.tokens""","""optimizer=agent.opt.state_dict(),bank=bank.pack(),tokens=agent.tokens""")
    ])

def build(src,dst):
    files={n:(src/n).read_text() for n in ['agent.py','world.py','cohort.py']}
    files['run.py']=runner(src)
    for name,content in files.items():
        compile(content,name,'exec')
        p=dst/name
        if p.exists():
            if p.read_text()!=content:raise ValueError(f'cannot overwrite {p.name}')
        else:
            with p.open('x') as f:f.write(content)

if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
