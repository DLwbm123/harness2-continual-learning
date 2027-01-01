"""Descriptive exact-prefix reproduction using independent, restored histories."""
from collections import Counter
from pathlib import Path
from statistics import mean
import math,json

def summarize(cal,val,choice,free):
    from credit import values
    check=values(cal,val,(4,5))
    picked=choice['use']
    out={}
    for tag,a in free.items():
        hits={(v['idx'],v['t'],v['rep']):v['pick']for v in a['data']}
        rows=[]
        for i in picked:
            n=len(check[i]['delta'])
            for r in range(2):
                x=[hits[i,j,r]for j in range(n)]
                length=next((j for j,a in enumerate(x)if a!=1),n)
                rows.append(dict(x=x,correct=sum(a==1 for a in x),invalid=sum(a==-1 for a in x),
                         first=length>0,all=length==n,path=length,late=x[-1]==1,
                         value=sum(check[i]['delta'][:length]),
                         proxy=sum(b for b,a in zip(check[i]['delta'],x,strict=True)if a==1)))
        z=out[tag]=dict(n=len(rows))
        for v in ['correct','invalid','first','all','path','late','value','proxy']:z[v]=sum(o[v]for o in rows)
        z['step']={}
        for kind in ('go','open','move'):
            pos=[(x['idx'],x['t'])for x in cal['views']if x['idx']in picked and x['verb']==kind]
            count=Counter(hits[i,j,r]for i,j in pos for r in range(2))
            z['step'][kind]=[count[1],count[-1],2*len(pos)]
    return out

if __name__=='__main__':
    z=json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())
    if 'free' in z:print(summarize(z['calibration'],z['validation'],z['proof']['choice'],z['free']))
