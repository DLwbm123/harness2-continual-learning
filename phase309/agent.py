"""Action policies and online GRPO with a detachable exploration condition."""
import math, random, string
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM

LABELS=string.ascii_uppercase+string.ascii_lowercase+string.digits+'αβγδεζηθικλμνξοπρστυφχψω'
T=.85

class Update(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.left=nn.Parameter(torch.empty(8,base.in_features,device=base.weight.device))
        self.right=nn.Parameter(torch.zeros(base.out_features,8,device=base.weight.device))
        nn.init.kaiming_uniform_(self.left,a=math.sqrt(5))
    def forward(self,x):
        delta=F.linear(F.linear(x.to(torch.bfloat16),self.left.to(torch.bfloat16)),self.right.to(torch.bfloat16))
        return self.base(x)+delta.to(x.dtype)*2

class Agent:
    def __init__(self):
        self.token=AutoTokenizer.from_pretrained('model',local_files_only=True)
        self.net=AutoModelForCausalLM.from_pretrained('model',local_files_only=True,torch_dtype=torch.bfloat16,
                            attn_implementation='sdpa').to('cuda:0')
        self.net.requires_grad_(False)
        torch.manual_seed(309)
        for layer in self.net.model.layers[-8:]:
            for key in ['q_proj','v_proj']:
                setattr(layer.self_attn,key,Update(getattr(layer.self_attn,key)))
        self.net.eval()
        self.params=[p for p in self.net.parameters() if p.requires_grad]
        self.initial=[p.detach().clone() for p in self.params]
        self.chars=[s for s in LABELS if len(self.token.encode(s,add_special_tokens=False))==1]
        ix=[self.token.encode(c,add_special_tokens=False)[0] for c in self.chars]
        assert len(ix)==len(set(ix)) and len(ix)>=62
        self.head=self.net.lm_head.weight.detach()[ix].float().contiguous()
        print('loaded',len(ix),sum(p.numel() for p in self.params),flush=True)
    def reset(self):
        with torch.no_grad():
            for p,q in zip(self.params,self.initial): p.copy_(q)
        self.opt=torch.optim.AdamW(self.params,lr=3e-5,weight_decay=0.0)
        self.tokens=0
        self.peak=0
        torch.cuda.reset_peak_memory_stats()
    def encode(self,state,example):
        options=state['menu']
        assert 1<=len(options)<=len(self.chars),len(options)
        menu='\n'.join(c+' '+a for c,a in zip(self.chars,options))
        text=('You act in a text household simulator. Choose one allowed command to accomplish the task. '
              'Use the observations to track objects, changes and explored places. '
              'Avoid repeated commands that made no progress. Output only the letter or digit labeling your action.\n')
        if example:text+='Previous experience, possibly irrelevant: '+example+'\n'
        text+='Task: '+state['goal']+'\nActions so far: '+'; '.join(state['actions'])[-950:]
        text+='\nRecent observations:\n'+'\n'.join(state['obs'][-3:])[-1000:]
        text+='\nAllowed commands:\n'+menu+'\nTask: '+state['goal']+'\nNext action label:'
        return self.token.apply_chat_template([{'role':'user','content':text}],add_generation_prompt=True,enable_thinking=False,tokenize=True)
    def forward(self,rows):
        assert all(0<len(r)<=2048 for r in rows)
        L=max(map(len,rows))
        b=len(rows)
        ix=torch.tensor([r+[self.token.pad_token_id]*(L-len(r)) for r in rows],device='cuda')
        lens=torch.tensor(list(map(len,rows)),device='cuda')
        mask=torch.arange(L,device='cuda')[None,:]<lens[:,None]
        self.tokens+=sum(map(len,rows))
        hidden=self.net.model(input_ids=ix,attention_mask=mask.long(),use_cache=False).last_hidden_state
        return hidden[torch.arange(b,device='cuda'),lens-1].float()
    def logits(self,h,n,offset,temperature):
        raw=(h+offset)@self.head.T
        valid=torch.arange(len(self.chars),device=h.device)[None,:]<n[:,None]
        return (raw/temperature).masked_fill(~valid,-torch.inf)
    @torch.no_grad()
    def sample(self,states,bank,arm,train):
        sizes=torch.tensor([len(s['menu']) for s in states],device='cuda')
        rows=[self.encode(s,None) for s in states]
        h=self.forward(rows)
        offset=torch.zeros_like(h)
        x=None
        if train and bank.example:
            # Every condition collects the same extra forward for compute matching.
            ref=[self.encode(s,bank.example) for s in states]
            x=self.forward(ref)-h
            if arm=='H':offset=x.clone()
            if arm in ('S','R') and bank.u is not None:
                axis=bank.random_axis if arm=='R' else bank.u
                offset=(x@bank.u)[:,None]*axis
            if arm=='H':
                offset.mul_((2/(offset@self.head.T).abs().amax(1,keepdim=True).clamp_min(2)))
        logits=self.logits(h,sizes,offset,T if train else 1.)
        logp=logits.log_softmax(1)
        if not train:
            return logits.argmax(1).tolist(),None
        # Independent seeded draws within each task. Same uniform for a paired
        # task, trajectory and decision index across alternative policies.
        prob=logp.exp()
        draws=torch.tensor([s['rng'].random() for s in states],device='cuda')
        action=torch.minimum((prob.cumsum(1)<=draws[:,None]).sum(1),sizes-1)
        picked=logp.gather(1,action[:,None]).flatten()
        score=(self.head[action]-prob@self.head)/T
        flips=(logits.argmax(1)!=self.logits(h,sizes,torch.zeros_like(h),T).argmax(1)).sum()
        batch=(rows,sizes,offset,action,picked,x,score,flips)
        return action.tolist(),batch
    def update(self,batches,returns,group,bank):
        r=torch.tensor(returns,dtype=torch.float32,device='cuda').reshape(-1,group)
        std=r.std(dim=1,unbiased=False,keepdim=True)
        useful=(std>1e-5)
        adv=torch.where(useful,(r-r.mean(1,keepdim=True))/std.clamp_min(1e-5),0.).flatten()
        self.opt.zero_grad(set_to_none=True)
        n=sum(len(ids) for ids,_ in batches)
        check=0.
        if not useful.any():
            return dict(active=0,max_error=0.,norm=0.,decisions=n)
        # Re-evaluate the exact behavior policy, with identical masks, inputs,
        # temperature and constant per-decision perturbations, before one step.
        for ids,batch in batches:
            rows,sizes,offset,act,old,x,g,_=batch
            aa=adv[ids]
            if x is not None:bank.collect(x,g,aa)
            if not aa.any():continue
            cur=self.logits(self.forward(rows),sizes,offset,T).log_softmax(1).gather(1,act[:,None]).flatten()
            delta=(cur.detach()-old).abs().max().item()
            if not math.isfinite(delta) or delta>0.002:
                raise RuntimeError(f'policy mismatch {delta}')
            check=max(check,delta)
            loss=-(aa*cur).sum()/n
            loss.backward()
        norm=nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True).item()
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return dict(active=int(useful.sum().item()),norm=norm,max_error=check,decisions=n)

class Bank:
    def __init__(self):
        self.example=None
        self.u=self.random_axis=None
        self.mem=[]
        self.seed=torch.Generator(device='cuda').manual_seed(50031)
    def collect(self,x,g,a):
        # Subsample observed decisions uniformly in finish().
        good=a.abs()>1e-6
        if good.any(): self.mem.append((x[good].detach(),g[good].detach(),a[good].detach()))
    @torch.no_grad()
    def finish(self,states,rewards):
        idx=max(range(len(states)),key=lambda i:rewards[i])
        if rewards[idx]>0:
            s=states[idx]
            self.example=s['goal']+' Observed interaction: '+'; '.join(s['evidence'][-5:])
        if not self.mem:return
        x,g,a=[torch.cat(k) for k in zip(*self.mem)]
        ix=torch.randperm(x.shape[0],generator=self.seed,device='cuda')[:256]
        x,g,a=x[ix],g[ix],a[ix]
        self.mem.clear()
        if not (a>0).any():return
        z=F.normalize(x,dim=-1)
        # Solve the spectral problem in a maximum of 8 observed directions.
        vals,v=torch.linalg.eigh(z@z.T)
        keep=(vals>1e-5).nonzero().flatten()[-8:]
        if keep.numel()==0:return
        Q=(z.T@v[:,keep])/vals[keep].sqrt()
        X=z@Q
        G=(F.normalize(g,dim=-1)@Q)*a[:,None]
        matrix=(G.T@X+X.T@G)/(2*len(a))
        eig,U=torch.linalg.eigh(matrix)
        if eig[-1].item()<=1e-7:return
        self.u=F.normalize(Q@U[:,-1],dim=0)
        self.random_axis=F.normalize(torch.randn(self.u.shape,device='cuda',generator=self.seed),dim=0)
