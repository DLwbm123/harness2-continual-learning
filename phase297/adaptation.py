"""One frozen vLLM engine. A learned low-rank readout can act on native agent turns only."""
from collections import Counter
import json
import time
import torch
import torch.nn.functional as F
from device import Device, PRIVATE, event


class Active(Device):
    def __init__(self):
        super().__init__()
        self.run=self.model.llm_engine.model_executor.driver_worker.worker.model_runner
        self.layer=self.run.model.logits_processor
        self.dim=self.run.model.config.hidden_size
        self.stats=Counter()
        self.parameters={}
        self.handle=None
        self.audit_preview=None

    def install(self, weights):
        self.clear()
        for prefix,(columns,left,right) in weights.items():
            assert self.dim==left.shape[0] and left.shape[1]==right.shape[0]
            assert right.shape[1]==len(columns) and len(columns)==len(set(columns))
            assert len(prefix)>0 and torch.isfinite(left).all() and torch.isfinite(right).all()
            self.parameters[prefix]=(torch.tensor(columns,device="cuda",dtype=torch.long),
                                     left.float().cuda(),right.float().cuda())
        if self.parameters:
            self.longest=max(map(len,self.parameters))
            self.handle=self.layer.register_forward_hook(self.apply)
        self.stats=Counter()

    def clear(self):
        if self.handle is not None:
            self.handle.remove()
        self.handle=None
        self.parameters={}
        self.audit_preview=None

    def apply(self,mod,args,out):
        batch=self.run.input_batch
        assert out.ndim==2 and len(batch.req_ids)==len(out) and len(args[1])==len(out)
        for j,rid in enumerate(batch.req_ids):
            if rid not in self.routes:
                prompt=tuple(self.run.requests[rid].prompt_token_ids)
                assert prompt in self.roles, "Unknown vLLM prompt"
                role=self.roles[prompt]
                self.routes[rid]=role
                self.stats['routed_'+role]+=1
            role=self.routes[rid]
            if role!='agent_response':
                continue
            seq=batch.req_output_token_ids[j]
            if self.audit_preview is not None:
                # Training-only verification at a forced branch. Disabled for all evaluation calls.
                prefix=self.audit_preview
            elif not seq or len(seq)>self.longest:
                continue
            else:
                prefix=tuple(seq)
            row=self.parameters.get(prefix)
            if row is None:
                continue
            tok,left,right=row
            h=F.normalize(args[1][j].float(),dim=0)
            d=((h @ left) @ right).clamp(-2.8,2.8)
            assert torch.isfinite(d).all()
            z=out[j]
            before=z.argmax()
            z.index_add_(0,tok,d.to(z.dtype))
            self.stats['branch_positions']+=1
            self.stats['argmax_flips']+=int(z.argmax()!=before)
            self.stats['nonzero']+=int(d.abs().max()>1e-6)
            self.stats['absolute_max_sum']+=float(d.abs().max())
        return out

    def complete(self,jobs):
        if not self.parameters:
            return super().complete(jobs)
        assert self.audit_preview is None
        self.routes={}
        self.roles={}
        for job in jobs:
            role=job["role"]
            assert (role=='agent_response')==bool(job.get('tools'))
            ids=tuple(self.tokenizer.apply_chat_template(job['messages'],tools=job.get('tools') or None,
                                                        tokenize=True,add_generation_prompt=True))
            assert self.roles.setdefault(ids,role)==role
        try:
            results=super().complete(jobs)
            assert Counter(self.routes.values())==Counter(j['role'] for j in jobs)
            return results
        finally:
            self.routes={}
            self.roles={}


@torch.no_grad()
def forced(e,ids,choices,role=None):
    saved=[]
    def trace(mod,args,out):
        # Chunked prefill may expose more than one call. Only the last position generates a token.
        if len(out):
            assert len(out)==1 and tuple(args[1].shape)==(1,e.dim)
            saved[:] = [(F.normalize(args[1][0].float(),dim=0).clone(),
                         out[0,choices].float().clone(), int(out[0].argmax()))]
    if role is not None:
        e.roles={tuple(ids):role}
        e.routes={}
    else:
        assert e.handle is None
    t=e.layer.register_forward_hook(trace)
    try:
        val=e.model.generate([{'prompt_token_ids':ids}],e.params(temperature=0.,max_tokens=1),use_tqdm=False)
        x,s,arg=saved[-1]
        out=val[0].outputs[0]
        assert list(val[0].prompt_token_ids)==ids
        if int(out.token_ids[0])!=arg:
            # Tied logits can be resolved differently by the sampler.
            e.stats['probe_ties']+=1
        if role is not None:
            assert list(e.routes.values())==[role]
        with (PRIVATE/'usage.jsonl').open('a') as f:
            f.write(json.dumps(dict(role='probe' if role is None else 'isolation_check',at=time.time(),
                                    n=len(ids),m=len(out.token_ids),stop=out.finish_reason))+'\n')
        return x.cpu(),s.cpu()
    finally:
        t.remove()


def audit(e,weights,runner):
    if not weights:
        return dict(groups=0,checked=False)
    folder=PRIVATE/'record_check'
    pre=max(weights,key=lambda k:float(weights[k][1].square().sum()))
    choices,l,r=weights[pre]
    ids=e.tokenizer.apply_chat_template([dict(role='user',content='Please check my order.')],
                                        tools=runner.schemas,tokenize=True,add_generation_prompt=True)+list(pre)
    e.clear()
    x,before=forced(e,ids,choices)
    e.install(weights)
    e.audit_preview=pre
    try:
        for role in ['user_simulator_response','adviser','nl_assertions_eval','optimizer']:
            _,same=forced(e,ids,choices,role)
            # Prefix caching can change low bits. No parameter operation is allowed in a protected role.
            assert e.stats['branch_positions']==0
        _,after=forced(e,ids,choices,'agent_response')
        assert e.stats['branch_positions']==1 and e.stats['nonzero']==1
        summary=dict(checked=True,groups=len(weights),changes=e.stats['branch_positions'],
                     protected_calls=4,delta=float((after-before).abs().max()),
                     predicted_delta=float(((x@l.float())@r.float()).clamp(-2.8,2.8).abs().max()))
        assert math_finite(summary['predicted_delta']) and math_finite(summary['delta'])
        return summary
    finally:
        e.clear()


def math_finite(x):
    return float('-inf') < x < float('inf')
