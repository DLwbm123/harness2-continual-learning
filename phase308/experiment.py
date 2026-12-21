"""No scoring import. Fit from visible acquisition prefixes, then execute each held-out policy."""
import json,time,gzip
from types import SimpleNamespace
from pathlib import Path
from collections import defaultdict
import torch
from policy import Local
from actor import Turn,opening
from evobench.runner import Dataset,stable_order
from evobench.session import EpisodeSession,visible_task,visible_tools
from engine import Engine,basis,ARMS,HEADER,LAYERS,SEEDS,WIDTH

H=Path(__file__).resolve().parent
OLD=H.parent/'trial307'/'record'
REC=H/'record'
OUT=H/'output'

def save(path,data):
    tmp=path.with_suffix('.tmp')
    b=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    tmp.write_bytes(gzip.compress(b,1) if path.suffix=='.gz' else b)
    tmp.replace(path)

def read(path):
    b=path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix=='.gz' else b)

def log(phase,**x):
    print(json.dumps(dict(time=int(time.time()),phase=phase,**x)),flush=True)

def rows(split):
    ds=Dataset(H/'input')
    items=[]
    for k,c in enumerate(read(H/'cohort.json')):
        fam=c['family']
        tools=ds.tools(fam)
        data=stable_order(ds.instances(fam,split),fam,11)
        assert len(data)==(5 if split=='test' else c['train'])
        for j,x in enumerate(data):
            if split=='acquisition' and not 4<=j<8:
                continue
            items.append(SimpleNamespace(k=k,j=j,x=x,request=opening(visible_task(x)),
                                  tools=tools,menu=visible_tools(tools)))
    return items

class Play(Turn):
    def __init__(self,t,arm):
        self.env=EpisodeSession(t.x,t.tools,100)
        super().__init__(t.request,t.menu,self.env.call_tool,'')
        self.arm=arm
        self.k=t.k
        self.j=t.j
        self.times=[]
        self.energy=torch.zeros((3,3),dtype=torch.double)
        self.writes=0
        self.ids=[]

    def finish(self):
        assert self.reason and self.ncalls==len(self.env.events)
        return dict(reason=self.reason,visible=self.transcript,
                trajectory=self.env.trajectory(declared_complete=self.reason=='answer',
                      artifact_snapshot=dict(inspection_status='uninspectable',claims=[])),
                times=self.times,writes=self.writes,energy=self.energy.tolist(),ids=self.ids)

def pair(net,q,note):
    assert not q.note
    a=q.render(net)+list(HEADER)
    q.note=note
    try:
        b=q.render(net)+list(HEADER)
    finally:
        q.note=''
    return a,b

def learn(net,eng,books):
    blocks=[]
    counts=[]
    for i,t in enumerate(rows('acquisition')):
        old=read(OLD/f'fit-{t.k}-{t.j}.json.gz')[0]
        assert t.request==old['visible'][0]['content']
        q=Play(t,'A')
        pairs=[]
        for entry in old['replies']:
            assert not q.reason
            if tuple(entry['token_ids'][:len(HEADER)])==HEADER:
                pairs.append(pair(net,q,books[t.k]))
            q.respond(net,SimpleNamespace(**entry))
        assert q.transcript==old['visible']
        counts.append(len(pairs))
        blocks.append(eng.capture(pairs) if pairs else None)
        if (i+1)%9==0:
            log('discover',done=i+1,points=sum(counts))
    assert len(blocks)==36
    v,frac=basis(blocks)
    eng.install(v)
    return dict(counts=counts,fraction=frac,layers=LAYERS,seeds=SEEDS,width=WIDTH)

def batch(net,eng,books,tasks):
    states=[{k:Play(t,k) for k in ARMS} for t in tasks]
    for step in range(18):
        groups=[]
        for family in states:
            common=defaultdict(list)
            for q in family.values():
                if q.reason is None:
                    assert q.steps==step
                    common[tuple(q.render(net))].append(q)
            groups.extend((list(key),g) for key,g in common.items())
        if not groups:
            break
        assert all(len(ids)+net.cap<=net.limit for ids,_ in groups)
        heads=net.generate([ids for ids,_ in groups],'header',eng.head)
        active=[]
        other=[]
        for (ids,g),out in zip(groups,heads,strict=True):
            tok=list(out.token_ids)
            if tuple(tok)==HEADER:
                a,b=pair(net,g[0],books[g[0].k])
                assert a==ids+tok
                active.append((a,b,g))
            elif out.finish_reason=='length' and len(tok)==len(HEADER):
                other.append((ids+tok,g,tok))
            else:
                for q in g:
                    q.ids.append(tok)
                    q.respond(net,out)
        if other:
            more=net.generate([i for i,_,_ in other],'other',eng.rest)
            for (_,g,pre),out in zip(other,more,strict=True):
                for q in g:
                    toks=pre+list(out.token_ids)
                    q.ids.append(toks)
                    q.respond(net,SimpleNamespace(token_ids=toks,finish_reason=out.finish_reason))
        if active:
            ds=eng.capture([(a,b) for a,b,_ in active])
            for (a,b,g),diff in zip(active,ds,strict=True):
                arms=[q.arm for q in g]
                results=eng.action(a,diff,arms)
                for q,(resp,dose,n) in zip(g,results,strict=True):
                    q.times.append(step)
                    q.writes+=n
                    q.energy+=torch.tensor(dose,dtype=torch.double)
                    tokens=list(HEADER)+list(resp.token_ids)
                    q.ids.append(tokens)
                    q.respond(net,SimpleNamespace(token_ids=tokens,finish_reason=resp.finish_reason))
        for t,group in zip(tasks,states,strict=True):
            dest=REC/f'episodes-{t.k}-{t.j}.json.gz'
            if all(q.reason for q in group.values()) and not dest.exists():
                save(dest,{k:q.finish() for k,q in group.items()})
    assert all(q.reason for g in states for q in g.values())

@torch.inference_mode()
def main():
    torch.manual_seed(300)
    torch.set_num_threads(4)
    net=Local()
    eng=Engine(net)
    books=read(OLD/'books.json.gz')
    assert len(books)==9 and all(books)
    info=learn(net,eng,books)
    lock=OUT/'locked.json'
    if not lock.exists():
        save(lock,dict(info=info,time=time.time()))
    else:
        old=read(lock)['info']
        assert old['counts']==info['counts']
        assert torch.allclose(torch.tensor(old['fraction']),torch.tensor(info['fraction']))
    log('locked',energy=info['fraction'])
    cases=rows('test')
    assert len(cases)==45
    remaining=[t for t in cases if not (REC/f'episodes-{t.k}-{t.j}.json.gz').exists()]
    for start in range(0,len(remaining),5):
        todo=remaining[start:start+5]
        batch(net,eng,books,todo)
        log('test',done=len(list(REC.glob('episodes-*.json.gz'))),meters=net.meters)
    assert len(list(REC.glob('episodes-*.json.gz')))==45
    save(OUT/'done0.json',dict(n=45,arms=ARMS,meters=net.meters))
    log('done',n=45)

if __name__=='__main__':
    main()
