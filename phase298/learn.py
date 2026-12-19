"""Extend the two-block shadow test to all seen groups and a nonzero prior."""
from collections import Counter
from pathlib import Path
import torch
from fit import fit, RIDGE
from consolidate import Study
from device import PRIVATE, OUT, write, read, event
from collect import sample, workflow


def pad(prior,cols,dim):
    state=torch.zeros((dim,len(cols)),dtype=torch.float64)
    if prior is not None:
        old,matrix=prior
        state[:,torch.searchsorted(cols,old)]=matrix
    return {0:state}


class Stream(Study):
    def __init__(self,history,t,prior,cols):
        assert RIDGE==.32
        self.dim=history[0]['x'].numel()
        self.empty=pad(prior,cols,self.dim)
        def ids(role,old):
            return list(dict.fromkeys(r['id'] for r in history if r['role']==role and (r['task']<t)==old))
        self.candidates=ids('fit',True)
        self.past=ids('probe',True)
        self.future=ids('probe',False)
        self.probes=set(self.past+self.future)
        current=ids('fit',False)
        self.steps=[current[:8],current[8:]]
        assert len(self.candidates)==16*t and len(self.past)==4*t
        assert len(current)==16 and len(self.future)==4
        assert not self.probes.intersection(self.candidates+current)
        xs=torch.stack([r['x'].double() for r in history])
        targets=torch.zeros((len(history),len(cols)),dtype=torch.float64)
        pairs=torch.stack([r['pair'] for r in history])
        targets.scatter_(1,torch.searchsorted(cols,pairs),torch.stack([r['y'].double() for r in history]))
        keys=[r['id'] for r in history]
        n=Counter(keys)
        q=torch.tensor([1./n[k] for k in keys],dtype=torch.float64)
        self.mats={0:(xs,targets,q,keys)}
        self.plain=[self.empty]
        for batch in self.steps:
            self.plain.append(self.advance(self.plain[-1],batch))

    def screen_delta(self,selected):
        # The inherited matrix is shared by both sides of every shadow test.
        # Screen only the proposed residual, never an SVD of the whole state.
        old=self.advance(self.empty,selected)[0]-self.empty[0]
        installed=self.plain[-1][0]
        if not old.count_nonzero():
            return installed,[]
        u,s,v=torch.linalg.svd(old,full_matrices=False)
        xs,_,_,ids=self.mats[0]
        new=xs[[i for i,k in enumerate(ids) if k in self.future]]
        directions=[]
        eligible=[]
        for j in range(min(2,len(s))):
            if float(s[j])<=1e-10:
                continue
            vec=(u[:,j:j+1]*s[j])@v[j:j+1]
            stat=self.test({0:self.empty[0]+vec})
            energy=float((new@vec).square().mean())
            ok=energy>0 and stat['R']>=0 and stat['P']>1e-8
            stat.update(index=j+1,singular=float(s[j]),energy=energy,eligible=ok,used=False)
            directions.append(stat)
            if ok:
                eligible.append((stat,vec))
        if eligible:
            rec,vec=max(eligible,key=lambda p:(p[0]['R']+p[0]['P'],p[0]['energy']))
            rec['used']=True
            installed=installed+vec
        return installed,directions


def compress(cols,w):
    u,s,v=torch.linalg.svd(w,full_matrices=False)
    keep=s>max(float(s[0])*1e-7,1e-10)
    left=(u[:,keep]*s[keep]).float().contiguous()
    right=v[keep].float().contiguous()
    err=float((w-left.double()@right.double()).abs().max())
    assert err<1e-4
    return (cols,left,right),dict(rank=left.shape[1],max_error=err,delta_norm=float(w.norm()))


def evaluate(e,training,tests,feedback):
    torch.set_num_threads(4)
    tag='g' if feedback is not None else 'u'
    history=[]
    prior_seq=prior_slow=None
    for t in range(4):
        rows=sample(e,training[t],t,feedback)
        assert {v['id'] for v in rows}=={s['id'] for s in training[t]}
        history.extend(rows)
        cols=torch.cat([r['pair'] for r in history]).unique(sorted=True)
        stream=Stream(history,t,prior_slow,cols)
        selected,valuations,directions=[],[],[]
        if t:
            selected,valuations=stream.rank()
            installed,directions=stream.screen_delta(selected)
        else:
            installed=stream.plain[-1][0]
        assert len(selected)==t*4
        plain=pad(prior_seq,cols,stream.dim)
        for step in stream.steps:
            plain=stream.advance(plain,step)
        prior_seq=(cols,plain[0])
        prior_slow=(cols,installed)
        seq,s_seq=compress(*prior_seq)
        identical=torch.equal(installed,plain[0])
        slow,s_slow=(seq,s_seq) if identical else compress(*prior_slow)
        record=dict(positions=len(rows),changed=sum(r['changed'] for r in rows),columns=len(cols),
                    candidates=valuations,selected=len(selected),directions=directions,seq=s_seq,slow=s_slow,
                    diff_norm=float((installed-plain[0]).norm()),same=identical)
        write(OUT/f'step{tag}{t}.json',record)
        event('fit',group=tag,task=t,selected=len(selected),same=identical,
              accepted=sum(r['used'] for r in directions))
        note=workflow(e,training[t],selected,t) if tag=='u' else ''
        for j in ([t] if t!=3 else [3,0,1,2]):
            def decode(arm,params=None,extra='',same_as=None):
                name=f'{tag}{arm}{t}_{j}'
                if same_as is None:
                    e.predict(tests[j],name,extra,params)
                else:
                    ref=f'{tag}{same_as}{t}_{j}'
                    result=read(PRIVATE/(ref+'.json'))
                    result['reused']=ref
                    write(PRIVATE/(name+'.json'),result)
            decode('seq',seq)
            decode('slow',slow,same_as='seq' if identical else None)
            if tag=='u':
                decode('fast',None,note)
                decode('joint',slow,note)
