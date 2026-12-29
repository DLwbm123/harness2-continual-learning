"""Synthetic control, gradient and replay checks. No benchmark files or model weights."""
from types import SimpleNamespace as Obj
from pathlib import Path
from decisions import decision,describe,work,schedule,progress
from compare import analyze

def checks():
    for n in (0,1,79,192):
        all_jobs=[(h,i,k) for s in (0,1) for h in (0,1) for i,k in schedule(n,s,h)]
        assert len(all_jobs)==len(set(all_jobs))==4*n
        for i in range(n):
            assert (i in work(n,0,0))==(i in work(n,1,1))
    def case(i):
        k=i%2
        rows=[dict(cmd=cmd,gain=[.5*int(k==cmd),0.,0.],usable=3,first=0.) for h in (0,1) for cmd in (0,1)]
        return dict(i=i,paths=rows,room=i%4,scene=i%6,**decision(rows))
    pairs=[case(i) for i in range(12)]
    assert not describe(pairs[:11])['admitted'] and describe(pairs)['admitted']
    assert not analyze(dict(examples=[],gate=describe([])))['passed']
    p=case(0)['paths']
    p[0]['usable']=1
    assert decision(p)['case']=='cut'
    p=case(0)['paths']
    p[0]['gain'][0]=0
    assert decision(p)['case']=='tie'
    p[1]['gain'][0]=1
    assert decision(p)['case']=='opposite'
    meta=[dict(scene=i,stage=(0,1,2,3,5)[i//4],layout=i%9) for i in range(20)]
    rows=[dict(h=h,i=i,scene=i,first=[0,0,1,2],usable=[4]*4,gain=[[0.]*4]*3+[[0.,0.,.2,0.]]) for i in range(20) for h in (0,1)]
    raw=dict(examples=pairs,gate=describe(pairs),probe=meta,trials=rows,
             recall=[dict(h=h,i=i,scene=i%6,kind=[0,2,3,1]) for h in range(4) for i in range(12)])
    assert analyze(raw,100)['passed']
    for r in rows:r['usable'][1]=1
    assert not analyze(raw,0)['checks']['matched']
    print('decision, coverage, paired streams and sensitivity OK')

def split_check():
    from tempfile import TemporaryDirectory
    from split import allocate,room
    with TemporaryDirectory(dir='.') as tmp:
        root=Path(tmp)
        cohort=[dict(family='f'+str(j),fit=[],held=[],probe=[]) for j in range(6)]
        cohort[0]['fit']=[f'a{k}-100/z' for k in range(408)]
        groups={k:[[f'{k}{n}-100/z' for n in range(31)]] for k in 'TVWA'}
        before={'A':[[f'z{k}-100/z' for k in range(40)]]}
        last=[[f'x{k}-100/z' for k in range(22)]]
        extra=[dict(source=f'w{k}-100/z') for k in range(40)]
        for j in (0,1,2,3,5):
            for roomno in range(12):
                for q in range(2 if j==1 else 1):
                    path=root/f'f{j}-{q}-{roomno}'/'z'
                    path.mkdir(parents=True)
                    (path/'game.tw-pddl').touch()
        a,b,meta=allocate(cohort,[],groups,before,last,extra,root)
        assert len(a)==12 and len(b)==20 and meta['train_rooms']==6
        assert not {room(r['source']) for r in a}&{room(r['source']) for r in b}
    print('synthetic reservations OK')

def replay_check():
    from unittest.mock import patch
    import check
    class Env:
        def send(self,kind,items,audit=False):
            assert not audit
            if kind=='start':
                self.t=[0]*len(items)
                return [['Your task is to: z',['c','a']] for i in items]
            values=[]
            for j,item in enumerate(items):
                if item is None:
                    values.append(None)
                    continue
                self.t[j]+=1
                values.append([None if self.t[j]>=3 else [str(self.t[j]),['c','a']],None])
            return values
    cases=[dict(source='x',history=['a']*i,menus=[('a','c')]*(i+1),prompts=['0','1','2'][:i+1],
                state={'value':0.},rec={'scene':i}) for i in range(3)]
    def pick(e,req,states,rows,t,h,fit):
        return ['c' if s['live'] and j!=1 else None for j,s in enumerate(states)]
    with patch.object(check,'render',lambda sp,full,acts,goal,menu:str(len(acts))),patch.object(check,'choose',pick),\
         patch.object(check,'apply',lambda s,a:dict(value=s['value']+.2)):
        result=check.probe(Env(),Obj(spec={}),None,list(enumerate(cases)),0)
        assert [r['usable'] for r in result['rows']]==[4,0,4]
        assert [r['ended'] for r in result['rows']]==[1,0,1]
        assert result['steps']==7 and abs(progress(result['rows'][2]['gain'])-.2)<1.e-7
        cases[1]['prompts'][1]='bad'
        try:check.restore_histories(Env(),{},cases)
        except AssertionError:pass
        else:raise AssertionError('prompt mismatch allowed')
    print('mixed histories, parse failure and changed prompt rejection OK')

def mini():
    import torch
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from agent import Update
    from bank import pack
    from update import paired,train,flat,forward,T,snapshot
    torch.manual_seed(173)
    torch.set_num_threads(1)
    cfg=Qwen3Config(vocab_size=64,hidden_size=48,intermediate_size=96,num_hidden_layers=2,
                   num_attention_heads=4,num_key_value_heads=2,head_dim=12,max_position_embeddings=128,
                   pad_token_id=0,bos_token_id=1,eos_token_id=2,attention_dropout=0.)
    net=Qwen3ForCausalLM(cfg).eval()
    net.requires_grad_(False)
    for name in ('q_proj','v_proj'):
        setattr(net.model.layers[-1].self_attn,name,Update(getattr(net.model.layers[-1].self_attn,name)))
    m=Obj(net=net,token=Obj(pad_token_id=0),params=[p for p in net.parameters() if p.requires_grad])
    def example(i,x,y):
        c=dict(original=dict(ids=[7,8]+x,start=2),alt=dict(ids=[7,8]+y,start=2))
        return pack(c,dict(i=i,scene=0,w=.5,prefer=1),None,True)
    v=[example(0,[2,3,7],[2,4,5]),example(1,[6],[6,9])]
    z=[example(0,[4],[2,4,6]),example(1,[4,2],[5,9])]
    gaps=paired(m,v,True)
    a=flat([p.grad for p in m.params])
    net.zero_grad(set_to_none=True)
    objective=0.
    for row,score in zip(v,gaps,strict=True):
        values=[]
        for ids in row['ids']:
            logits,target=forward(m,[dict(ids=ids,start=2,raw=[0.]*(len(ids)-2))])
            values.append((logits/T).log_softmax(-1)[torch.arange(len(target)),target].sum())
        d=(values[0]-values[1])/(sum(row['lengths'])/2)
        assert abs(float(d.detach())-score)<1.e-4
        objective=objective+torch.nn.functional.softplus(score-d)*row['w']/24
    objective.backward()
    b=flat([p.grad for p in m.params])
    assert float((a-b).norm()/a.norm())<.015
    row=dict(ids=[7,8,5,9,12],start=2,t=0,adv=1.,raw=[0.]*3,competition=[0.]*3)
    with torch.no_grad():
        logits,y=forward(m,[row])
        row['raw']=logits.log_softmax(-1)[torch.arange(len(y)),y].tolist()
    before=flat(snapshot(m))
    models,detail=train(m,[row],[v,z])
    assert torch.equal(before,flat(snapshot(m))) and len(models)==3
    assert all(a['response']['mean_kl']<=.02 for a in detail['arms'])
    print('common prefix cancellation, objective equivalence and three separate updates OK')

if __name__=='__main__':
    import sys
    checks()
    split_check()
    if '--rules-only' not in sys.argv:
        replay_check()
        mini()
