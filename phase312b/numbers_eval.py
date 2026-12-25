"""Greedy same-prefix checks of the current action head and observation window."""
import json
from pathlib import Path
import torch
from safetensors.torch import save_file
from agent import Agent, Update
from longer import Agent as Longer
from measure import add, run, ROLE

def export(model):
    if ROLE=='D':
        record=torch.load('previous.pt',map_location='cpu',weights_only=True)
        assert record['arm']=='D' and record['next_stage']==12
        with torch.no_grad():
            for p,v in zip(model.params,record['params'],strict=True):
                assert v.shape==p.shape and torch.isfinite(v).all()
                p.copy_(v)
    target=Path('entry'+ROLE)
    target.mkdir(exist_ok=True)
    saved={}
    index=0
    for name,mod in model.net.named_modules():
        if not isinstance(mod,Update):continue
        assert name.split('.')[-1] in ('q_proj','v_proj')
        assert int(name.split('.')[2]) in range(28,36)
        for letter,value in zip('AB',[mod.left,mod.right]):
            assert model.params[index] is value
            assert value.numel()>0 and torch.isfinite(value).all()
            saved['base_model.model.'+name+'.lora_'+letter+'.weight']=value.detach().cpu().bfloat16().contiguous()
            if letter=='B':
                assert bool(value.count_nonzero())==(ROLE=='D')
            index+=1
    assert index==32 and sum(v.numel() for v in saved.values())==851968
    cfg=dict(peft_type='LORA',r=8,lora_alpha=16,lora_dropout=0.,target_modules=['q_proj','v_proj'],
             inference_mode=True,bias='none',task_type='CAUSAL_LM',base_model_name_or_path='model')
    (target/'adapter_config.json').write_text(json.dumps(cfg))
    save_file(saved,str(target/'adapter_model.safetensors'))

def context(model,state,mode):
    ordinary=model.encode(state,None)
    if mode=='O':
        cuts=max(0,len(state['obs'])-3)
        cuttext=len('\n'.join(state['obs'][-3:]))>1000
        return ordinary,cuts,int(cuttext)
    assert mode=='H'
    if len(state['obs'])<=3 and len('\n'.join(state['obs']))<=1000:
        return ordinary,0,0
    for i in range(len(state['obs'])):
        full=Longer.encode(model,dict(state,obs=state['obs'][i:]),None)
        if len(full)<=2048:return full,i,0
    return ordinary,len(state['obs']),1

class Labels:
    def __init__(self):
        self.model=Agent()
        self.model.reset()
        export(self.model)
        self.ids=torch.tensor([self.model.token.encode(ch,add_special_tokens=False)[0] for ch in self.model.chars],
                              device=self.model.head.device)
        assert len(self.ids)==len(set(self.ids.tolist())) and self.model.net.lm_head.bias is None
    @torch.inference_mode()
    def __call__(self,states,mode,t):
        m=self.model
        sizes=torch.tensor([len(s['menu']) for s in states],device=m.head.device)
        rows=[]
        for s in states:
            row,removed,partial=context(m,s,mode)
            rows.append(row)
            add(s,'inputs',len(row))
            add(s,'outputs')
            add(s,'observation_cuts',partial)
            add(s,'history_cuts',int(removed>0))
            s['stats']['max_input']=max(s['stats'].get('max_input',0),len(row))
        h=m.forward(rows)
        pred=m.logits(h,sizes,0.,1.).argmax(1)
        chosen=[s['menu'][i] for s,i in zip(states,pred.tolist(),strict=True)]
        # Separate full-vocabulary check. Incoming BF16 activations, BF16 native head.
        full=m.net.lm_head(h.to(m.net.lm_head.weight.dtype)).float()
        mask=torch.arange(len(m.chars),device=h.device)[None,:]<sizes[:,None]
        valid=full[:,self.ids].masked_fill(~mask,-torch.inf)
        allowed=(full.argmax(1)[:,None]==self.ids[None,:])&mask
        report=torch.stack([allowed.any(1).float(),(valid.argmax(1)==pred).float(),
                            (full.argmax(1)==self.ids[pred]).float(),
                            (valid.logsumexp(1)-full.logsumexp(1)).exp()],dim=1)
        for s,vals in zip(states,report.tolist(),strict=True):
            for key,x in zip(('free_valid','chosen_valid','unforced_top','menu_mass'),vals):add(s,key,x)
        if mode=='O' and t in (0,5,15,25,35,45):
            menus=[sorted(s['menu']) for s in states]
            other=[m.encode(dict(s,menu=menu),None) for s,menu in zip(states,menus,strict=True)]
            other_ids=m.logits(m.forward(other),sizes,0.,1.).argmax(1).tolist()
            for s,menu,j,a in zip(states,menus,other_ids,chosen,strict=True):
                if len(menu)>1:
                    add(s,'label_checks')
                    add(s,'label_perturbed',int(menu[j]!=a))
        return chosen

if __name__=='__main__':
    assert torch.cuda.device_count()==1
    run(Labels(),'OH')
