"""Supplementary overlap with the historical actors' commands. Never vote on the primary test."""
from collections import Counter
from pathlib import Path
import json
from common import load,OUT
from bank import rebuild,ACTIVE
from sample import jobs

def measure():
    assert load(Path('guard.exit'))==0
    bank,_,_=rebuild()
    result=[]
    for slot in (0,1):
        for j in ACTIVE:
            work=jobs(bank,j,slot)
            for start in range(0,len(work),8):
                batch=[load(OUT/f'{j}.{slot}.{a}.{start}.draw') for a in range(4)]
                for row in zip(*batch,strict=True):
                    i,h=row[0]['i'],row[0]['h']
                    b=bank[i]
                    rec=b['case']['rec']
                    p=rec['policy']
                    q=p['K'] or p['S']
                    assert q and b['o'][q]!=b['o'][0]
                    assert b['preferred']==(q if b['o'][q] else 0)
                    u,v=b['case']['commands'][0],b['case']['commands'][q]
                    assert u!=v
                    response=[(0 if r['cmd'] is None else 1 if r['cmd']==u else 2 if r['cmd']==v else 3) for r in row]
                    assert all((r['i'],r['h'])==(i,h) for r in row)
                    result.append(dict(update=j,i=i,h=h,choices=response))
    assert len({(r['update'],r['i'],r['h']) for r in result})==len(result)==430
    return result

if __name__=='__main__':
    print(json.dumps(dict(records=measure()),separators=(',',':')))
