"""Exploratory check confined to earlier Wake proposals. Run in the completed 322 runtime."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tokenizers import Tokenizer
from verify import get
from decide import Table
from common import load
from effects import Effects,Calibration,harvest,select
from decide import nominate
from random import Random
def pilot(tok):
    split=load(Path('sets.json'))
    tbl=Table()
    mem=Effects()
    result=[]
    for j in range(6):
        got=[]
        if j:
            got=[r for r in load(Path('output')/f'{j}.0.coded') if r['role']=='A']
            z=[c for h in (0,1) for c in nominate(tbl,get('A',j,h),split['A'][j][h*2:h*2+2],tok,'A',j,h)]
            flag=Counter()
            for r,c in zip(got,z,strict=True):
                assert c['rec']=={k:v for k,v in r.items() if k!='o'}
                menu=list(c['menus'][-1])
                state=c['state']
                Random(300+r['scene']*100+r['idx']).shuffle(menu)
                u=c['commands'][0]
                qs=mem.scores(state,c['history'],menu)
                fr=old.scores(state,c['history'],menu)
                a=select(qs,u,menu)
                b=select(fr,u,menu)
                flag['n']+=1
                flag['counterfactual']+=int(a!=u)
                flag['content']+=int(a!=b)
                flag['ties']+=int(sum(int(qs[x]==qs[a]) for x in menu)>1)
                flag['zero']+=int(qs[a]==0.)
                known=c['commands']
                win=select({k:qs[k] for k in known},u,[a for a in menu if a in known])
                fixed=select({k:fr[k] for k in known},u,[a for a in menu if a in known])
                flag['u']+=r['o'][0]
                flag['online']+=r['o'][known.index(win)]
                flag['frozen']+=r['o'][known.index(fixed)]
                flag['oracle']+=max(r['o'])
                for p,op in zip(known[1:],r['o'][1:]):
                    if op==r['o'][0]:continue
                    direction=1 if qs[p]>qs[u] else -1 if qs[p]<qs[u] else 0
                    flag[['flat','correct','wrong'][(op-r['o'][0])*direction]]+=1
            result.append(dict(flag))
        tbl.commit(j,[get('A',j,s) for s in (0,1)],got,tok)
        for side in (0,1):
            mem.add(harvest(get('A',j,side),split['A'][j][side*2:side*2+2],tok))
        if not j:old=deepcopy(mem)
    return result
if __name__=='__main__':
    print(pilot(Tokenizer.from_file('model/tokenizer.json')))
