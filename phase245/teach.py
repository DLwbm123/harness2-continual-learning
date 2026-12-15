"""Two counterbalanced tasks. Only training dialogues and simulation feedback enter here."""
from pathlib import Path
import json,time,math
import torch
import torch.nn.functional as F
import memory,rollout,factors as f
import repair

def split_rows(items):
    users=list(dict.fromkeys(items['owners']))
    chunks=torch.tensor_split(torch.arange(len(users)),min(len(users),10))
    return [torch.tensor([j for j,k in enumerate(items['owners']) if k in {users[i]for i in q}],
                         device='cuda')for q in chunks]

def loss(state,table,target,head):
    return float(F.binary_cross_entropy_with_logits(f.score(table,state,head),target))

def probabilities(scores):
    return torch.sigmoid(scores/2.).clamp(.02,.98)

def block_fit(state,head,data,target,index,other=None):
    return f.fit(state,head,f.subset(data,index),target[index],teaching=other)

def acquire(m,source,seed):
    groups=split_rows(source)
    buf=m.features(source['X'])
    experts=f.active([buf[i]for i in groups[0].tolist()])
    table=f.route(buf,experts)
    target=probabilities(f.logits(m,source['weak']))
    ab=f.initial(seed)
    prior=loss(ab,table,target,m.head)
    for index in groups:
        ab=block_fit(ab,m.head,table,target,index)
    info=dict(count=len(buf),blocks=len(groups),prior=prior,post=loss(ab,table,target,m.head),
              action_fraction=float((target>.5).float().mean()),experts=experts.tolist())
    return experts,ab,table,target,info

def lessons(m,source,experts,old):
    prompts=source['synthetic']
    assert len(prompts)%2==0
    info={'generated_pairs':len(prompts)//2}
    if not prompts:
        info['verified_pairs']=0
        return None,info
    table=f.route(m.features(prompts),experts)
    old_score=f.score(table,old,m.head).view(-1,2)
    # The generator intends one executable and one unanswerable request.
    # A pair must also be separable by the earlier student, without external labels.
    valid=(old_score[:,0]>0)&(old_score[:,1]<0)
    info['verified_pairs']=int(valid.sum())
    info['positive_fraction']=float((old_score>0).float().mean())
    if not valid.any():return None,info
    rows=(torch.nonzero(valid).flatten()[:,None]*2+torch.arange(2,device='cuda')).flatten()
    return (f.subset(table,rows),probabilities(old_score.flatten()[rows])),info

def transitions(source,old_table,target):
    # Same interaction only. Contrast a retrospectively weak "act" turn
    # with an adjacent "wait" turn. No external rewards or label bits.
    ids=source['owners']
    q=target.detach().cpu().tolist()
    members={}
    for j in range(1,len(ids)):
        if ids[j]!=ids[j-1] or (q[j]>.5)==(q[j-1]>.5):continue
        strength=min(abs(q[j]-.5),abs(q[j-1]-.5))
        if strength<.10:continue
        pair=(j,j-1) if q[j]>.5 else (j-1,j)
        if ids[j] not in members or members[ids[j]][0]<strength:
            members[ids[j]]=(strength,pair)
    info={'observed_transitions':len(members),
          'wait_then_act':sum(int(p[0]>p[1])for _,p in members.values())}
    if not members:return None,info
    index=torch.tensor([j for _,p in members.values() for j in p],device='cuda')
    return (f.subset(old_table,index),target[index],index),info

def transfer(m,source,next_task,seed):
    e,ab,old_table,old_target,info=acquire(m,source,seed)
    synthetic,tinfo=lessons(m,source,e,ab)
    info.update(tinfo)
    teach,info_real=transitions(source,old_table,old_target)
    info.update(info_real)
    rng=torch.Generator().manual_seed(13721+seed)
    normal=blank=ab
    head,c=m.head,m.axis
    states={'first':ab,'P':ab,'D':ab,'Z':ab,'SD':ab,'R':ab}
    groups=split_rows(next_task)
    assert len(groups)>=2
    early=len(groups)//2
    cur=f.route(m.features(next_task['X']),e)
    target=probabilities(f.logits(m,next_task['weak']))
    bank=memory.Bank(m,source['notes'])
    bank.batch([u for _,_,u in next_task['current']])
    annotated=[rollout.gate(d,h,bank(u))for d,h,u in next_task['current']]
    sd=probabilities(f.score(f.route(m.features(annotated),e),ab,head))
    info.update(second_blocks=len(groups),boundary=early,ordinary_fraction=float((target>.5).float().mean()),
                teacher_fraction=float((sd>.5).float().mean()))
    info['teachers']=[]
    triggered=[]
    for t,ix in enumerate(groups):
        before=states['P']
        states['P']=block_fit(before,head,cur,target,ix)
        if t<early:
            same=f.subset(cur,ix)
            states['SD']=block_fit(states['SD'],head,cur,target,ix,(same,sd[ix],.25))
            if synthetic is not None:
                sx,sy=synthetic
                offsets=torch.arange(len(sy),device='cuda').roll(-8*t)[:8]
                for flag in [True,False]:
                    proto=normal if flag else blank
                    labels=sy[offsets] if flag else torch.full_like(sy[offsets],.5)
                    sol=block_fit(proto,head,cur,target,ix,(f.subset(sx,offsets),labels,.25))
                    if flag:normal=sol
                    else:blank=sol
            if teach is None:
                states['D']=states['Z']=states['R']=states['P']
            else:
                # Rank experiential pairs by response degradation during ordinary learning.
                tx,ty,old_index=teach
                now=f.score(tx,states['P'],head).view(-1,2)
                start=f.score(tx,ab,head).view(-1,2)
                drop=(start[:,0]-start[:,1])-(now[:,0]-now[:,1])
                pair=torch.argsort(drop,stable=True,descending=True)[:4]
                rows=(pair[:,None]*2+torch.arange(2,device='cuda')).flatten()
                batch=f.subset(tx,rows)
                triggered.append(old_index[rows])
                rnd=torch.randperm(len(old_target),generator=rng)[:len(rows)].cuda()
                states['R']=block_fit(states['R'],head,cur,target,ix,
                                    (f.subset(old_table,rnd),old_target[rnd],.25))
                info['teachers'].append({'n':len(pair),'positive':int((drop[pair]>0).sum())})
                for k,y in [('D',ty[rows]),('Z',torch.full_like(ty[rows],.5))]:
                    states[k]=block_fit(states[k],head,cur,target,ix,(batch,y,.25))
        else:
            for k in ['SD','D','Z','H','T','V','R','U','J','K']:
                states[k]=block_fit(states[k],head,cur,target,ix)
        if t+1==early:
            p,d,z=[states[k] for k in ('P','D','Z')]
            if synthetic is None:
                states['U']=p
            else:
                states['U'],info['synthetic_repair']=f.repair(p,normal,blank,c)
            states['H']=tuple(x+y-w for x,y,w in zip(p,d,z))
            states['T'],info['repair']=f.repair(p,d,z,c)
            prefix=torch.cat(groups[:early])
            def risk(s):
                return (loss(s,old_table,old_target,head),loss(s,f.subset(cur,prefix),target[prefix],head))
            rp=risk(p);rt=risk(states['T'])
            take=rt[0]<rp[0] and rt[1]<=rp[1]+.02
            states['V']=states['T'] if take else p
            used=torch.cat(triggered).unique()if triggered else torch.empty(0,device='cuda',dtype=torch.long)
            for name in ['J','K']:
                states[name],info[name]=repair.restore(head,c,ab,p,d,z,(old_table,old_target,used),
                                                      (cur,target,prefix),name=='J')
            info['risk']=dict(plain=rp,contrast=rt,applied=take)
    out={};info['diagnostics']={}
    for key,state in states.items():
        row=f.effective(state,c)
        out[key]=f.package(e,row)
        pred=f.Decision(m,out[key])
        tmp={}
        for label,x,y in [('old',old_table,old_target),('recent',cur,target)]:
            values=f.score(x,pred.state,head,True)
            base=f.score(x,ab,head,True)
            normal=f.score(x,f.projected(f.effective(states['P'],c),c),head,True)
            tmp[label]=dict(weak=float(F.binary_cross_entropy_with_logits(values,y)),n=len(y),
                        action=int((values>0).sum()),vs_first=int(((values>0)!=(base>0)).sum()),
                        vs_plain=int(((values>0)!=(normal>0)).sum()),mean=float(values.mean()),
                        mean_delta=float((values-normal).abs().mean()))
        info['diagnostics'][key]=tmp
    return out,info

def verify(m,packages,prompts):
    verification={}
    for key,pack in packages.items():
        v=f.Decision(m,pack).verify(prompts)
        verification[key]=v
        print('verify',key,v,flush=True)
    return verification
