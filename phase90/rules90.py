"""The same set of historical codes protects slow revision and tests partial recurrence."""
from pathlib import Path
import math
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase87").is_dir() else "trial")+str(i))


sys.path.insert(1,str(stage(87)))
from case87 import K,SEEDS,SCENES,N
ARMS=("frozen","original","initial","slow","fast","instant","shared","nearest","fallback","both")


def evidence(n,hit,width):
    assert n>0 and 0<=hit<=n and 0<=width<=K
    if not width or width==K or hit*K<=n*width:
        return 0.
    value=hit*math.log(hit*K/(n*width))
    if n>hit:
        value+=(n-hit)*math.log((n-hit)*K/(n*(K-width)))
    return value


def scope(counts):
    n=sum(counts)
    assert n>=8 and len(counts)==K
    return [i for i,v in enumerate(counts) if evidence(n,v,1)>=math.log(9*K)]


def partial(z,old,codes):
    total=[0]*len(codes)
    limit=math.log(9*max(1,len(codes)))
    supported=[set(c) for c in codes]
    direct=[]
    taken=[]
    for j,(x,original) in enumerate(zip(z,old,strict=True),1):
        flag=0
        agree=0
        for t,b in enumerate(supported):
            if x in b:
                flag|=1<<t
                total[t]+=1
                if evidence(j,total[t],len(b))>=limit:
                    agree|=1<<t
        direct.append(int(original) if original>=0 else (flag or -1))
        taken.append(int(original) if original>=0 else (agree or -1))
    return direct,taken
