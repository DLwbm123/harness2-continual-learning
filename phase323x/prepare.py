"""Freeze the cases before making any new gradient, output or replay measurement."""
from pathlib import Path
from common import load,OUT,save
from bank import rebuild,ACTIVE

def definition(bank,active,counts):
    return dict(counts=counts,stages=list(ACTIVE),cases=[
        dict(stage=r['stage'],scene=r['scene'],source=r['src'],opposite=int(r['preferred']!=0)) for r in bank],
        teaching=[len(active[j]) for j in ACTIVE])

if __name__=='__main__':
    assert load(Path('eligible.json'))==dict(complete=True,pass_all=False)
    data=definition(*rebuild())
    f=OUT/'fixed'
    if f.exists():assert load(f)==data
    else:save(f,data)
    print(data['counts'],data['teaching'])
