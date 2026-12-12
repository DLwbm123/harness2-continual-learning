"""Conditional inverse of the mean coincidence matrix. The current map is independent of actions."""
from itertools import combinations
from statistics import mean
from sequence import ARMS

NAMES=("match","inverse","frozen","mixed")
PAIRS=tuple(combinations(range(len(ARMS)),2))


def inverse_column(old,table,r):
    # D has three eigenspaces: differences within a group, across groups, and the constant.
    z=[int(a==r) for a in table]
    if old is None:
        return [(v-6/76)/(1-6/76) for v in z]
    same,diff=3/7,12/245
    w=[0]*11
    for a,v in zip(old,z,strict=True):
        w[a]+=v
    return [(v-w[a]/7)/(1-same)+(w[a]/7-1/11)/(1+6*same-7*diff)+1/77
            for v,a in zip(z,old,strict=True)]


class Estimate:
    def __init__(self,old,now):
        self.now=now
        self.u=[inverse_column(old,now,r) for r in range(11)]
        self.n=0
        self.total=[[0.]*len(ARMS) for _ in NAMES]

    def observe(self,p,receipt):
        # b is either zero, a unit vector at the reference, or the two-policy mixture.
        r=self.u[receipt]
        ia,ib=p[0],p[2]
        fa,fb=self.u[self.now[ia]],self.u[self.now[ib]]
        t=self.total
        for j,i in enumerate(p):
            t[0][j]+=self.now[i]==receipt
            t[1][j]+=r[i]
            a=r[i]+(i==ia)-fa[i]
            b=r[i]+(i==ib)-fb[i]
            t[2][j]+=a
            t[3][j]+=.5*(a+b)
        self.n+=1

    def evaluate(self,c):
        # Only after all estimates for the current batch have been formed.
        out={}
        d=[(c[i]-c[j])/self.n for i,j in PAIRS]
        for k,values in zip(NAMES,self.total,strict=True):
            v=[(values[i]-values[j])/self.n for i,j in PAIRS]
            errors=[a-b for a,b in zip(v,d,strict=True)]
            out[k]=dict(mae=mean(map(abs,errors)),bias=mean(errors),
                        direction=sum(a*b>0 for a,b in zip(v,d,strict=True)),decisive=sum(b!=0 for b in d))
        return out
