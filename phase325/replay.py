"""Compute all candidate scores before starting either continuation stream."""
from pathlib import Path
from collections import Counter
from copy import deepcopy
from common import load,OUT,stamp,save
from paths import replay,follow
from practice import subsets,reconstruct,lock,wait
from value import Forecast,ranking,describe

def identify(c):
    r=c['rec']
    return [r['scene'],r['sample']]

def probe(sim,spec,cases):
    jobs=[(c,a) for c in cases for a in (0,1)]
    states,steps=replay(sim,spec,jobs)
    meta=[]
    for (c,a),s in zip(jobs,states,strict=True):
        assert tuple(s['act'][:-1])==c['history'] and s['act'][-1]==c['commands'][a]
        meta.append(describe(s['state'],s['menu'] if s['active'] else None,s['act'][-1],c['history']))
    return dict(steps=steps,keys=[identify(c) for c in cases],after=[meta[i:i+2] for i in range(0,len(meta),2)])

def read_after(j,eligible,side=None,sim=None,spec=None):
    result=[None]*len(eligible)
    steps=0
    if side is not None:
        chunk=eligible[side::2]
        for offset in range(0,len(chunk),4):
            path=OUT/f'{j}.{side}.{offset}.once'
            if not path.exists():save(path,probe(sim,spec,chunk[offset:offset+4]))
    for s in (0,1):
        chunk=eligible[s::2]
        seq=[]
        for offset in range(0,len(chunk),4):
            path=OUT/f'{j}.{s}.{offset}.once'
            r=wait(path) if side is not None else load(path)
            assert r['keys']==[identify(c) for c in chunk[offset:offset+4]]
            assert len(r['after'])==len(r['keys'])
            steps+=r['steps']
            seq+=r['after']
        result[s::2]=seq
    return result,steps

def freeze(tok,side=None,sim=None,spec=None):
    split=load(Path('sets.json'))
    memory=Forecast()
    fixed=None
    carried=[]
    evidence=[]
    for j in range(6):
        group=[]
        opportunities=[]
        pool=Counter()
        steps=0
        if j:
            for s in subsets(split,j):
                selected,alts,n=reconstruct(split,j,s,tok)
                group+=selected
                pool.update(all=n,sampled=len(alts),kept=len(selected))
                for r in alts:
                    for k in ('tokens','tries','illegal','same','unaligned'):pool[k]+=r[k]
            assert len({tuple(identify(c)) for c in group})==len(group)
            features,steps=read_after(j,group,side,sim,spec)
            for c,signal in zip(group,features,strict=True):
                signs=[cmd in c['history'] for cmd in c['commands']]
                score,values=ranking(fixed,memory,signal,signs)
                if j==1:assert score['M']==score['F']
                opportunities.append(dict(key=identify(c),scores=score,values=values,
                    available=[z[0] if z is not None else 0 for z in signal]))
            if j>=2:carried.extend(group)
        old=dict(memory.counts)
        for s in subsets(split,j):
            rows=load(OUT/f'{j}.{s}.orig')['rows']
            memory.update(rows,split[j][s*2:s*2+2],tok)
        if j==0:
            assert memory.counts['complete']>0
            fixed=deepcopy(memory)
        evidence.append(dict(stage=j,prior=old,updates=dict(memory.counts),pool=dict(pool),
                             steps=steps,ranking=opportunities,scenes=[4*j+i for i in range(len(split[j]))]))
        if side is not None:stamp('predicted',j,pool['kept'])
    data=dict(history=evidence)
    if side is not None:
        lock(OUT/f'{side}.rank',data)
        assert wait(OUT/f'{1-side}.rank')==data
    else:assert load(OUT/'0.rank')==load(OUT/'1.rank')==data
    return carried,evidence

def tasks(cases,side,h):
    return [(c,k) for i,c in enumerate(cases) if (i+h)%2==side for k in (0,1)]

def continuations(tok,e,sim,side):
    cases,_=freeze(tok,side,sim,e.spec)
    for h in (0,1):
        jobs=tasks(cases,side,h)
        for off in range(0,len(jobs),8):
            path=OUT/f'{h}.{side}.{off}.follow'
            work=jobs[off:off+8]
            if not path.exists():save(path,follow(sim,e,work,h))
            saved=load(path)
            assert [[row['scene'],row['rank'],row['cmd']] for row in saved['rows']]==[identify(c)+[k] for c,k in work]
            stamp('followed',h,off+len(work),len(jobs))
