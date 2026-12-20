"""Frozen local next-action model and the two upstream control types."""
import json, os, subprocess
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from evobench.methods.controls import (NoUpdateControl, TrajectoryRetrievalConfig,
                                      TrajectoryRetrievalControl, VisibleEpisode)
from slow import History, example

def compact(v):
    return json.dumps(v,ensure_ascii=False,separators=(',',':'))

class Policy:
    encoder_id='local-mean-last'
    revision='4b-2507'
    def __init__(self):
        assert os.environ['CUDA_VISIBLE_DEVICES']=='4' and torch.cuda.device_count()==1
        gpu=subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=uuid',
                                     '--format=csv,noheader'],text=True).strip()
        assert gpu.lower().removeprefix('gpu-')==str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
        root=Path('trial247/base').resolve()
        self.tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
        self.net=AutoModelForCausalLM.from_pretrained(root,torch_dtype=torch.bfloat16,
                    local_files_only=True,attn_implementation='sdpa').eval().to('cuda')
        self.dim=self.net.config.hidden_size
        assert self.dim==2560
        digits=[self.tok.encode(str(n),add_special_tokens=False) for n in range(10)]
        assert all(len(x)==1 for x in digits)
        self.head=self.net.lm_head.weight[[x[0] for x in digits]].float()
        self.calls=self.tokens=0
        self.cache={}
        print('ready',gpu,'memory MiB',torch.cuda.memory_allocated()//2**20,flush=True)

    def hidden(self,ids):
        assert 0<len(ids)<=16384
        self.calls+=1
        self.tokens+=len(ids)
        return self.net.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False).last_hidden_state[0]
    def encode(self,texts):
        out=[]
        for text in texts:
            # Memoization of a fixed encoder is only used for acquisition lookups.
            if text not in self.cache:
                vec=self.hidden(self.tok.encode(text,add_special_tokens=False)).float().mean(0)
                self.cache[text]=F.normalize(vec,dim=0).tolist()
            out.append(self.cache[text])
        return out
    def actions(self,context):
        ids=self.tok.apply_chat_template([{'role':'system','content':SYSTEM},
                {'role':'user','content':context}],tokenize=True,add_generation_prompt=True)
        x=self.hidden(ids)[-1].float()
        return F.normalize(x,dim=0).cpu(),(self.head@x).cpu()

SYSTEM="""You execute the current request in a simulated tool environment. Choose only the next action.
Follow current branch decisions, constraints and observed results. Use the tool evidence to resolve the
purpose of each operation. A previous trajectory is only an example, may have errors, and may follow
different branches. Never copy it blindly. Avoid repeating successful operations. Stop when the
applicable workflow is complete. Output one digit, the tool index, or 0 to finish."""
def describe(q):
    return compact({k:q[k] for k in ('request','branch_assignment','semantic_variant')})
def current(q,tools):
    menu=[]
    for i,v in enumerate(tools,1):
        assert not v['arguments_schema'].get('properties')
        menu.append(str(i)+' '+v['tool_id']+' '+str(v.get('source_evidence') or v['description']))
    state=q['initial_state']
    return ('\nTools\n'+'\n'.join(menu)+'\n0 finish\nCurrent request\n'+q['initial_message']+
            '\n'+describe(q)+'\nInitial conditions '+compact({k:state.get(k) for k in
                 ('constraints','entities','workflow_flags')})+'\nCurrent interaction\n')

class Player:
    def __init__(self,policy,arm):
        self.policy=policy
        self.arm=arm
        config=TrajectoryRetrievalConfig(policy.encoder_id,policy.revision,'{task_description}',2,12000)
        self.control=NoUpdateControl() if arm=='base' else TrajectoryRetrievalControl(config,policy)
        self.history=[]
        self.matrix=torch.zeros(policy.dim,10,dtype=torch.float64)
        self.factors=None
        self.n=0
    def solve(self,task,tools,call_tool,*,phase,checkpoint):
        assert phase in ('acquisition','test') and len(tools)==9
        learn=phase=='acquisition'
        desc=describe(task)
        snap=self.control.freeze()
        ctx=self.control.context_for(snap,desc)
        memory=ctx['visible_context']
        note=('Past examples\n'+memory+'\n') if memory else ''
        req=current(task,tools)
        turns=[]
        steps=[]
        actions=[]
        changed=0
        finished=False
        for _ in range(18):
            prompt=req+'\n'.join(turns)+'\nNext digit:'
            h,z=self.policy.actions(note+prompt)
            if learn and self.arm=='joint':
                x,b=self.policy.actions(prompt) if memory else (h,z)
                steps.append(example(self.n+1,x,b,z))
            if self.factors is not None:
                a,b=self.factors
                scores=z+((h@a)@b).clamp(-2.8,2.8)
            else:
                scores=z
            k=int(scores.argmax())
            changed+=int(k!=int(z.argmax()))
            actions.append(k)
            if k==0:
                finished=True
                break
            response=call_tool(tools[k-1]['tool_id'],{})
            turns.append(str(k)+' '+compact(response))
        self.last=dict(actions=actions,flips=changed,context=len(ctx['retrieved_episode_ids']),
                       terminated=finished)
        if learn:
            trace=desc+'\n'+'\n'.join(turns)+('\n0 finish' if finished else '\nBudget ended')
            self.pending=(VisibleEpisode(task['instance_id'],self.n+1,desc,trace),steps)
        return {'declared_complete':finished}

    def acquire(self):
        event,rows=self.pending
        self.control.acquire(event)
        self.n+=1
        self.history.extend(rows)
        self.pending=None
        if self.arm=='joint' and self.n%7==0:
            self.matrix,self.factors,info=History(self.history,self.matrix,self.n//7).consolidate()
            return info
