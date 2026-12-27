"""Optional deployment, after all training is sealed. No second environment at test time."""
from common import OUT,load
from core import credit
from measure import LIMIT,add
from rules import Repeats,review,switches
from template import render,pick

def final_switches(slot):
    assert all((OUT/(s+'.trained')).exists() for s in '57')
    last=load(OUT/f'{slot}.5.sample')
    return switches(last['rule']['after'],slot=='5')

class Review:
    def __init__(self,base,enabled):
        self.base=base
        self.enabled=enabled
        self.reset()

    def reset(self):
        self.stats=dict(events=0,enabled=0,valid=0,changed=0,requests=0,inputs=0,outputs=0,
                        immediate=0,**{'return':0})

    def __call__(self,states,mode,t):
        before=[s['stats'].get('fallback',0) for s in states]
        original=self.base(states,mode,t)
        out=original.copy()
        external=[]
        active=[]
        logs=self.stats
        for i,s in enumerate(states):
            if t==0:
                s['tracker']=Repeats()
                s['public']=dict(words=s['words'],value=0.,held=None,evidence=[],
                                 taken=set(),placed=set(),changed=set())
            fallback=before[i]!=s['stats'].get('fallback',0)
            external.append(fallback)
            if fallback:continue
            ctx=s['tracker'].offer(s['menu'],original[i],t,LIMIT)
            if ctx:
                logs['events']+=1
                logs[ctx]+=1
                if self.enabled[ctx]:active.append(i)
        logs['enabled']+=len(active)
        for _ in range(5):
            if not active:break
            prompts=[]
            for i in active:
                s=states[i]
                prompts.append(render(review(self.base.spec,original[i]),s['full'],s['actions'],
                                      s['goal'],sorted(s['menu'])))
            batch=self.base.llm.generate(prompts,self.base.params,lora_request=self.base.request,
                                         use_tqdm=False)
            retry=[]
            for i,item in zip(active,batch,strict=True):
                s=states[i]
                ni,no=len(item.prompt_token_ids),len(item.outputs[0].token_ids)
                assert ni+3072<=20480 and no<=3072
                logs['requests']+=1
                logs['inputs']+=ni
                logs['outputs']+=no
                add(s,'tries')
                add(s,'inputs',ni)
                add(s,'outputs',no)
                s['stats']['max_input']=max(s['stats'].get('max_input',0),ni)
                cmd,fix=pick(item.outputs[0].text,sorted(s['menu']))
                add(s,'prefix_fixed',int(fix))
                if cmd is None:
                    retry.append(i)
                else:
                    logs['valid']+=1
                    logs['changed']+=int(cmd!=original[i])
                    out[i]=cmd
            active=retry
        for i,s in enumerate(states):
            v=s['public']
            start=v['value']
            credit(v,out[i])
            s['tracker'].record(s['menu'],out[i],v['value']-start,external[i])
        return out
