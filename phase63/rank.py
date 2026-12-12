"""Exact structural diagnostic on the seven public historical tables, without model answers."""
from fractions import Fraction
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"phase58"))
from catalog import plans


def nullspace(rows,k):
    a=[[Fraction(x) for x in r] for r in rows]
    pivots=[]
    for j in range(k):
        i=len(pivots)
        active=next((u for u in range(i,len(a)) if a[u][j]),None)
        if active is None:
            continue
        a[i],a[active]=a[active],a[i]
        divisor=a[i][j]
        a[i]=[v/divisor for v in a[i]]
        for u,row in enumerate(a):
            if u!=i and row[j]:
                a[u]=[x-row[j]*y for x,y in zip(row,a[i],strict=True)]
        pivots.append(j)
    null=[]
    for j in range(k):
        if j not in pivots:
            vector=[Fraction(v==j) for v in range(k)]
            for i,p in enumerate(pivots):
                vector[p]=-a[i][j]
            assert all(sum(v for v,f in zip(vector,r,strict=True) if f)==0 for r in rows)
            null.append(vector)
    return null


if __name__=="__main__":
    historical=plans(580,7)
    rows=[]
    for t,table in enumerate(historical,1):
        rows.extend([[int(c==u) for c in table] for u in sorted(set(table))])
        null=nullspace(rows,77)
        unique=len(set(zip(*historical[:t])))
        recovered=sum(all(z[i]==0 for z in null) for i in range(77))
        print(t,unique,77-len(null),len(null),recovered)
