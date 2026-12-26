"""Generate fresh interactive trajectories. Shadow requests do not touch the simulator."""
from pathlib import Path
import math
import random
import time
from common import OUT,LIMIT,N,GROUP,T,WIDTH,BUDGET,config,save,load,seed,tag,policy,span,targets,stamp
from core import Simulator,observe,credit
from template import pick,render

def initial(obs):
    s=dict(actions=[],obs=[],full=[obs[0]],stop=False,value=0.,held=None,
           evidence=[],taken=set(),changed=set(),placed=set())
    observe(s,[obs[0],list(obs[1])],0)
    return s

def get_scenes(family):
    m=load(Path('cohort.json'))
    assert [x['family'] for x in m[:2]]==['pick_and_place_simple','pick_clean_then_place_in_recep']
    names=[k for x in m for split in ('fit','probe','held') for k in x[split]]
    assert len(set(names))==len(names)==264
    return [m[family]['fit'][i//GROUP] for i in range(N)]

class Engine:
    def __init__(self,device,stage):
        from vllm import LLM,SamplingParams
        from vllm.lora.request import LoRARequest
        from admit import wait_for_room
        self.spec=load(Path('template.json'))
        self.make=SamplingParams
        wait_for_room(BUDGET)
        self.llm=LLM(model='./model',tokenizer='./model',trust_remote_code=False,dtype='bfloat16',
                     max_model_len=20480,tensor_parallel_size=1,gpu_memory_utilization=.40,
                     max_num_seqs=8,enable_prefix_caching=True,max_num_batched_tokens=8192,
                     enable_lora=True,max_lora_rank=8,max_loras=1,max_cpu_loras=2,seed=31281,
                     enforce_eager=True,disable_log_stats=True,generation_config='vllm')
        self.tok=self.llm.get_tokenizer()
        self.zero=LoRARequest('entry0',1,str(policy(device,0).resolve()))
        self.current=self.zero if stage==0 else LoRARequest('entry1',2,str(policy(device,stage).resolve()))

    def draw(self,states,family,t,shadow):
        live=[i for i,s in enumerate(states) if not s['stop']]
        menus={i:sorted(states[i]['menu']) for i in live}
        prompts={i:render(self.spec,states[i]['full'],states[i]['actions'],states[i]['goal'],menus[i]) for i in live}
        req=self.zero if shadow else self.current
        tokens=tried=fixed=0
        selected=[None]*N
        rows=[None]*N
        for a in (0,1):
            todo=[i for i in live if selected[i] is None]
            if not todo:break
            params=[self.make(temperature=T,top_p=1.,top_k=-1,max_tokens=WIDTH,seed=seed(family,i,t,a),
                              logprobs=0) for i in todo]
            result=self.llm.generate([prompts[i] for i in todo],params,lora_request=req,use_tqdm=False)
            for i,x in zip(todo,result,strict=True):
                response=x.outputs[0]
                assert len(x.prompt_token_ids)+WIDTH<=20480 and len(response.token_ids)<=WIDTH
                tokens+=len(response.token_ids)
                tried+=1
                cmd,did=pick(response.text,menus[i])
                fixed+=int(did)
                if cmd is not None:
                    selected[i]=cmd
                    if not shadow:rows[i]=span(self.tok,x.prompt_token_ids,response,cmd)
        return selected,rows,dict(tokens=tokens,tries=tried,fixed=fixed)

def compare(left,right):
    assert len(left)==len(right)==N
    valid=[x!=y for x,y in zip(left,right,strict=True) if x is not None and y is not None]
    return dict(pairs=len(valid),changed=sum(valid),left_missing=left.count(None),right_missing=right.count(None))

def run(engine,sim,family,stage):
    obs=sim.send('start',get_scenes(family),audit=False)
    assert len(obs)==N
    states=[initial(o) for o in obs]
    shadow={}
    stats=dict(decisions=0,fallback=0,unaligned=0,tokens=0,tries=0,fixed=0)
    offered=set()
    history=[]
    for t in range(LIMIT):
        live=[i for i,s in enumerate(states) if not s['stop']]
        if not live:break
        if t==0 and stage==1:
            before,_,z0=engine.draw(states,family,t,True)
            repeat,_,z1=engine.draw(states,family,t,True)
            shadow.update(repeat=compare(before,repeat),tokens=z0['tokens']+z1['tokens'])
        actions,batch,log=engine.draw(states,family,t,False)
        if t==0 and stage==1:
            shadow['inherited']=compare(before,actions)
            stamp('first',shadow)
        for k,v in log.items():stats[k]+=v
        stats['decisions']+=len(live)
        for i in live:
            s=states[i]
            # Diagnostics only. No bonus, mask, prompt field or stopping rule uses the menu count.
            if any(len(w)>=3 and w[0]=='take' and w[1] in s['words']
                   for w in (a.lower().split() for a in s['menu'])):offered.add(i)
            if actions[i] is None:
                stats['fallback']+=1
                actions[i]=random.Random(seed(family,i,t,2)).choice(sorted(s['menu']))
            elif batch[i] is None:
                stats['unaligned']+=1
            assert actions[i] in s['menu']
            previous=s['value']
            credit(s,actions[i])
            if batch[i] is not None:batch[i]['gain']=s['value']-previous
            s['actions'].append(actions[i])
        history.append(batch)
        outcomes=sim.send('step',actions,audit=False)
        for i in live:
            x,flag=outcomes[i]
            assert flag is None
            s=states[i]
            if x is None:
                s['stop']=True
            else:
                s['full'].append(x[0])
                observe(s,[x[0],list(x[1])],t+1)
        stamp('turn',t+1,stats['tokens'],stats['decisions'],stats['fallback'],stats['unaligned'])
    rows=targets(history)
    assert len(rows)==stats['decisions']-stats['fallback']-stats['unaligned']
    stats.update(eligible=len(rows),nonzero=sum(abs(r['adv'])>1e-7 for r in rows),
                 proxy_sum=sum(s['value'] for s in states),proxy_full=sum(s['value']>.999 for s in states),
                 offered=len(offered),took=sum(bool(s['taken']) for s in states),
                 high_command_prob=sum(sum(r['raw'])>=math.log(.9) for r in rows),
                 high_active=sum(abs(r['adv'])>1e-7 and sum(r['raw'])>=math.log(.9) for r in rows),
                 eligible_gain=sum(r['gain'] for r in rows),command_tokens=sum(len(r['raw']) for r in rows))
    return rows,stats,shadow

def main():
    when=time.time()
    device,stage,family=config()
    key=tag(device,stage)
    engine=Engine(device,stage)
    sim=Simulator()
    try:
        rows,stats,shadow=run(engine,sim,family,stage)
    finally:
        sim.close()
    save(OUT/(key+'.rows'),rows)
    save(OUT/(key+'.sample'),dict(family=family,stage=stage,stats=stats,shadow=shadow,seconds=time.time()-when))
    stamp('sampled',stage,stats)

if __name__=='__main__':main()
