"""Materialize the single feedback fix from the frozen prior sources. No trainer imports."""
from pathlib import Path
import argparse

def render(src):
    code=(src/'run.py').read_text()
    edits=[
        ("    elif v=='put' and s['held']==obj:",
         "    elif v in ('put','move') and s['held']==obj:"),
        ("    bank.finish(states,rewards)",
         """    # Post-update diagnostic only. Never read this field in training.
    stat['placements']=sum(a.startswith('move ') for s in states for a in s['evidence'])
    bank.finish(states,rewards)"""),
    ]
    for before,after in edits:
        if code.count(before)!=1:raise ValueError('unexpected source')
        code=code.replace(before,after,1)
    return code

def materialize(src,dst):
    if not dst.is_dir():raise ValueError('create a new output directory')
    for name in ['agent.py','world.py','cohort.py','report.py','run.py']:
        code=render(src) if name=='run.py' else (src/name).read_text()
        p=dst/name
        if p.exists():
            if p.read_text()!=code:raise ValueError(f'refusing to overwrite {name}')
        else:
            with p.open('x') as f:f.write(code)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('frozen_source',type=Path)
    cli.add_argument('destination',type=Path)
    args=cli.parse_args()
    materialize(args.frozen_source,args.destination)
