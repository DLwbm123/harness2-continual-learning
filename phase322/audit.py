"""Check how often ranking can distinguish locations, using only private actor data."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from tokenizers import Tokenizer
from common import load,OUT
from decide import Table
from forecast import features
from verify import get,prepare

def report():
    split=load(Path('sets.json'))
    tok=Tokenizer.from_file('model/tokenizer.json')
    table=Table()
    summary={}
    for j in range(6):
        info=[]
        if j:
            info=load(OUT/f'{j}.0.coded')
            cases=prepare(split,table,j,tok)
            for c,r in zip(cases,info,strict=True):
                assert c['rec']=={k:v for k,v in r.items() if k!='o'}
                if r['role']!='B':continue
                pop=summary.setdefault(r['scene'],defaultdict(Counter))
                tried=set(c['history'])
                current=table.current
                u=c['commands'][0]
                k=c['commands'][r['policy']['K']]
                pool={}
                for cmd in c['menus'][-1]:
                    keys=features(cmd,c['state']['words'],tried)
                    if current.n[keys[0]] or cmd==u:pool[cmd]=current.score(keys)[2]
                top=[x for x,v in pool.items() if v==max(pool.values())]
                assert k in top
                for col,flag in [('any',True),('diff',k!=u),('accepted',r['policy']['PK']!=0),
                                 ('positive',r['o'][r['policy']['K']]>r['o'][0]),
                                 ('negative',r['o'][r['policy']['K']]<r['o'][0])]:
                    if not flag:continue
                    hist=pop[col]
                    hist.update(n=1,tied=int(len(top)>1),n_top=len(top),
                                go=int(k.startswith('go to ')),untried=int(k not in tried),
                                original_repeated=int(u in tried),original_top=int(u in top))
        table.commit(j,[get('A',j,s) for s in (0,1)],[r for r in info if r['role']=='A'],tok)
    return summary
if __name__=='__main__':print(json.dumps(report(),allow_nan=False))
