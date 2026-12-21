"""Two guarded jobs sharing one clock. References are only used by grade.py."""
import gzip, json, os, time
from pathlib import Path
from types import SimpleNamespace
import torch
from evobench.runner import Dataset, stable_order
from evobench.session import EpisodeSession, visible_task, visible_tools
from actor import Turn, opening, interact
from methods import Arm, teach
from policy import Local

H=Path(__file__).resolve().parent
REC=H/'record'
OUT=H/'output'
SEED=11

def log(stage, **kw):
    print(json.dumps(dict(time=int(time.time()),stage=stage,**kw)),flush=True)

def save(p,obj):
    p=Path(p)
    tmp=p.with_name(p.name+'.new')
    raw=json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    tmp.write_bytes(gzip.compress(raw,1) if p.suffix=='.gz' else raw)
    tmp.replace(p)

def read(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)

class Track(Turn):
    def __init__(self,t,book,checkpoint):
        self.env=EpisodeSession(t.x,t.tools,checkpoint)
        super().__init__(t.request,t.menu,self.env.call_tool,book)
        self.replies=[]

    def respond(self,net,r):
        self.replies.append(dict(token_ids=list(map(int,r.token_ids)),finish_reason=r.finish_reason))
        super().respond(net,r)

    def dump(self):
        assert self.reason and self.ncalls==len(self.env.events)
        return dict(reason=self.reason,replies=self.replies,visible=self.transcript,
                    trajectory=self.env.trajectory(declared_complete=self.reason=='answer',
                              artifact_snapshot=dict(inspection_status='uninspectable',claims=[])))

def rows(split):
    ds=Dataset(H/'input')
    cohorts=read(H/'cohort.json')
    assert len(cohorts)==9
    result=[]
    for k,c in enumerate(cohorts):
        family=c['family']
        tools=ds.tools(family)
        xs=stable_order(ds.instances(family,split),family,SEED)
        assert len(xs)==(5 if split=='test' else c['train'])
        for j,x in enumerate(xs[:12]):
            assert x['split']==split
            result.append(SimpleNamespace(k=k,j=j,tag=f'{k}-{j}',x=x,menu=visible_tools(tools),
                           tools=tools,request=opening(visible_task(x))))
    assert len({t.x['instance_id'] for t in result})==len(result)
    return result

def event_file(part,t):
    return REC/f'{part}-{t.tag}.json.gz'

def paired(net,tasks,notes,part):
    todo=[t for t in tasks if not event_file(part,t).exists()]
    for start in range(0,len(todo),9):
        batch=todo[start:start+9]
        turns=[Track(t,note,100) for t in batch for note in ('',notes[t.k])]
        interact(net,turns)
        for j,t in enumerate(batch):
            save(event_file(part,t),[q.dump() for q in turns[j*2:j*2+2]])
        log(part,n=min(start+9,len(todo)),total=len(todo),meters=net.meters)

def prepare(net):
    train=rows('acquisition')
    state=REC/'books.json.gz'
    if not state.exists():
        arms=[Arm('ace',None) for _ in range(9)]
        for i in range(4):
            batch=[t for t in train if t.j==i]
            turns=[Track(t,a.context(a.ctrl.freeze(),t.request),25)
                   for a,t in zip(arms,batch,strict=True)]
            interact(net,turns)
            stats=teach(net,[(a,t.x['instance_id'],q.observation())
                for a,t,q in zip(arms,batch,turns,strict=True)])
            save(REC/f'source-{i}.json.gz',dict(stats=stats,episodes=[q.dump() for q in turns]))
            log('source',n=i+1,additions=[s['added'] for s in stats],meters=net.meters)
        notes=[a.context(a.ctrl.freeze(),t.request) for a,t in zip(arms,batch,strict=True)]
        assert len(notes)==9 and all(isinstance(n,str) for n in notes)
        save(state,notes)
    notes=read(state)
    paired(net,[t for t in train if 4<=t.j<8],notes,'fit')
    paired(net,[t for t in train if 8<=t.j<12],notes,'val')
    save(OUT/'prepared.json',dict(meters=net.meters,sizes=[len(s) for s in notes]))
    log('prepared')

@torch.inference_mode()
def main():
    torch.manual_seed(300)
    torch.set_num_threads(4)
    net=Local()
    if not (OUT/'prepared.json').exists():
        prepare(net)
    else:
        from intervene import run
        run(net)

if __name__=='__main__':
    main()
