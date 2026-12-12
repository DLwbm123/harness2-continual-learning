"""Replay read-time exclusion from just the per-arrival frozen token and past write addresses."""
from collections import Counter,defaultdict
import math


class Ledger:
    def __init__(self,k,cover):
        self.k=k
        self.cover=cover
        self.hist=[]
        self.sources=[]

    def start(self):
        m=len(self.hist)
        self.prob=[[ (x+.5)/(sum(row)+.5*self.k) for x in row] for row in self.hist]
        self.scenarios=[]
        for i in range(m+1):
            keep=[j for j in range(m) if i!=j+1]
            if keep:
                self.scenarios.append((keep,[1./len(keep)]*len(keep)))
        self.logs=[0.]*len(self.scenarios)
        self.count=0
        self.frozen=[.5]*self.k
        self.credit=Counter()
        self.entries=[]
        self.keys=set()

    def step(self,z):
        if not self.hist:
            return -1,-1
        for h,(idx,weight) in enumerate(self.scenarios):
            terms=[w*self.prob[j][z] for j,w in zip(idx,weight)]
            s=sum(terms)
            self.logs[h]+=math.log(s/(1+self.count))-math.log(self.frozen[z]/(self.count+.5*self.k))
            for j,a in enumerate(terms):
                weight[j]+=a/s
        self.count+=1
        self.frozen[z]+=1.
        if self.logs[0]<math.log(9.):
            return -1,-1
        m=len(self.hist)
        top=self.scenarios[0][1]
        support=[j for j in range(m) if m==1 or self.logs[0]-self.logs[j+1]>=math.log(9.*m)]
        needed=self.cover*(1+self.count)
        choice=sum(1<<i for i in support) if sum(top[i] for i in support)>=needed else 0
        mass=0
        total=0.
        for j in sorted(range(m),key=lambda a:-top[a]):
            mass|=1<<j
            total+=top[j]
            if total>=needed:
                break
        return choice,mass

    def examine(self,z,addr,key,source):
        if key>0:
            self.keys.add(key)
        self.credit[addr]+=1
        self.entries.append((z,source,addr))
        if key<1:
            return dict(frozen=int(key<0),shared=int(key==0))
        picked=[j for j in range(len(self.hist)) if key&(1<<j)]
        leaders=[self.sources[j].most_common(1)[0][0] for j in picked]
        return dict(local=1,included=int(source in leaders),selected=len(picked),
                    **{"size"+str(len(picked)):1})

    def finish(self,last,note):
        if last<0:
            self.hist.append([0]*self.k)
            self.sources.append(Counter())
            assert self.credit[len(self.hist)]==len(self.entries)
        if last==0:
            assert self.credit[0]==len(self.entries)
        m=len(self.hist)
        assert note["n"]==m and note["written"]==[self.credit[i] for i in range(m+1)]
        assert note["masks"]==len(self.keys)
        assert sum(note["written"])==len(self.entries)
        assert all(not n or n>=8 for n in note["written"][1:])
        sources=[q.most_common(1)[0][0] if q else None for q in self.sources]
        same=0
        for z,source,addr in self.entries:
            assert 0<=addr<=m
            if addr:
                assert last<0 or last&(1<<(addr-1))
                self.hist[addr-1][z]+=1
                same+=int(source==sources[addr-1])
                self.sources[addr-1][source]+=1
        return dict(new=int(last<0),only_shared=self.credit[0],aligned=same,
                    written=len(self.entries)-self.credit[0],changes=note["changes"],
                    solves=note["solves"],sets=note["masks"])


def accumulate(tables,key,source,values):
    v=tables[key][source]
    for j,q in enumerate(values):
        v[j]+=q
    v[-1]+=1


def tables(arms):
    return defaultdict(lambda:defaultdict(lambda:[0]*(1+len(arms))))


def results(tab,arms,seed,interval,main="union"):
    def measure(data):
        counts={a:sum(q[j] for q in data.values()) for j,a in enumerate(arms)}
        def diff(a):
            i,j=arms.index(main),arms.index(a)
            return interval({0:{k:[v[i]-v[j],v[-1]] for k,v in sorted(data.items())}},seed)
        return dict(n=sum(q[-1] for q in data.values()),correct=counts,
                    diff={main+"-"+a:diff(a) for a in arms if a!=main})
    return {key:measure(data) for key,data in tab.items()}
