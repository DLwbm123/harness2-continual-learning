from pathlib import Path
from collections import Counter
import sys,json
sys.path.insert(0,'.')
from advice import _track
def select(root=Path('.')):
 table={}
 for k in 'JTHB':
    for off in range(0,27,8):
        for r in json.loads((root/'output'/(k+str(off)+'.json')).read_text())['rows']:
            n=r['fixes'][0] if r['fixes'] else len(r['steps'])
            q=r['summary']['q'];goal=r['goal']
            obj,dest=goal.split()[2],goal.split()[-1].rstrip('.')
            for t,z in enumerate(r['steps'][:n+1]):
                if t==0 or not r['steps'][t-1]['act'].startswith('take '+obj+' '):continue
                _,placed,held,_,here,_,_=_track(r['steps'][:t],z['menu'])
                if not held.startswith(obj+' '):continue
                done={x:v for x,v in placed.items() if x.startswith(obj+' ') and v.startswith(dest+' ')}
                if len(done)>1 or held in done:continue
                key=(q,tuple(x['act'] for x in r['steps'][:t]))
                a=dict(q=q,goal=goal,t=t,done=len(done),steps=r['steps'][:t],menu=z['menu'])
                if key in table:assert table[key]==a
                else:table[key]=a
 return [table[key] for key in sorted(table)]
