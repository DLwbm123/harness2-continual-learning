"""Two opposite votes, blind choices, then three matched responses per fork."""
import json
import os
from pathlib import Path
import time
from common import OUT,stamp,save,load
from core import Simulator
from select_action import nominate
from selector import decide,paired
from branch import rollout
from admit import wait_for_room

W=8

class Policy:
    def __init__(self):
        from vllm import LLM,SamplingParams
        from vllm.lora.request import LoRARequest
        self.spec=load(Path('template.json'))
        self.request=LoRARequest
        self.params=SamplingParams
        wait_for_room()
        self.llm=LLM(model='./model',tokenizer='./model',trust_remote_code=False,dtype='bfloat16',
                     max_model_len=20480,tensor_parallel_size=1,gpu_memory_utilization=.30,
                     kv_cache_memory_bytes=3584*1024*1024,max_num_seqs=W,enable_prefix_caching=True,
                     max_num_batched_tokens=4096,enable_lora=True,max_lora_rank=8,max_loras=1,
                     max_cpu_loras=2,seed=31281,enforce_eager=True,disable_log_stats=True,
                     generation_config='vllm')
        tok=self.llm.get_tokenizer()
        self.ids=[tok.encode(z,add_special_tokens=False) for z in ('A','B')]
        assert all(len(v)==1 for v in self.ids)
        self.ids=[x[0] for x in self.ids]
    def use(self,j):
        loc=Path('previous',f'entry5.{j}').resolve()
        assert (loc/'adapter_model.safetensors').exists()
        self.req=self.request(f'entry{j}',j,str(loc))
        test=['Choose one item. Apple, pear, cup.','What should you do with a closed drawer?']
        p=self.params(temperature=0.,max_tokens=1,logprobs=8)
        def warm(req):
            return [{int(k):float(v.logprob) for k,v in x.outputs[0].logprobs[0].items()}
                    for x in self.llm.generate(test,p,lora_request=req,use_tqdm=False)]
        a,b=warm(None),warm(self.req)
        diff=max(abs(u[k]-v[k]) for u,v in zip(a,b) for k in u.keys()&v.keys())
        assert 1.e-5<diff<100
        stamp('adapter',j,round(diff,5))
    def vote(self,cases,side):
        queries=[]
        for c in cases:
            text=c['prompt'].split('### HISTORY OF ACTIONS ###',1)[1]
            text=text.split('Admissible actions: ',1)[0]
            a,b=c['commands'][::2]
            if side:a,b=b,a
            content=('Compare two legal next moves in a household task. Decide which will make more '
                     'progress towards the stated goal over the next few steps.\n### HISTORY OF ACTIONS ###'+
                     text+'Admissible actions: '+str(list(c['menus'][-1]))+
                     '\n\nA: '+a+'\nB: '+b+'\nChoose the better move. Output only A or B.')
            queries.append(self.spec['outer'].replace('[input]',content))
        p=self.params(temperature=0.,max_tokens=1,allowed_token_ids=self.ids)
        responses=self.llm.generate(queries,p,lora_request=self.req,use_tqdm=False)
        votes=[]
        for y in responses:
            z,=y.outputs[0].token_ids
            votes.append(self.ids.index(z)^side)
        assert len(votes)==len(cases)
        return votes
    def draw(self,queries,seeds):
        ps=[self.params(temperature=.85,top_p=1.,top_k=-1,seed=n,max_tokens=640) for n in seeds]
        replies=self.llm.generate(queries,ps,lora_request=self.req,use_tqdm=False)
        for y in replies:
            z=y.outputs[0]
            assert len(y.prompt_token_ids)+640<=20480 and len(z.token_ids)<=640
            yield z.text,len(z.token_ids)

def wait(p):
    end=int(Path('deadline').read_text())-180
    while not p.is_file():
        if time.time()>=end:raise TimeoutError('peer did not finish')
        time.sleep(1.)
    return load(p)

def split(cases):
    # Cross over physical devices within each scene and reverse candidate order independently.
    count={}
    out=[]
    for c in cases:
        s=c['scene']
        h=count.get(s,0)
        out.append((h+s)%2)
        count[s]=h+1
    return out

def main():
    from tokenizers import Tokenizer
    side=['5','7'].index(os.environ['SLOT'])
    assert 1<=len(os.sched_getaffinity(0))<=2
    all_cases=nominate(Tokenizer.from_file('model/tokenizer.json'))
    diff=[c for c in all_cases if c['commands'][0]!=c['commands'][2]]
    assert len(all_cases)==310 and len(diff)==274
    assert [sum(c['scene']==i for c in diff) for i in range(2,12)]==[31,14,42,17,38,43,27,10,17,35]
    stamp('fixed',len(all_cases),len(diff))
    e=Policy()
    sim=Simulator()
    assert len(sim.pool)==1
    past=[]
    try:
        for j in range(1,6):
            cases=[c for c in diff if c['stage']==j]
            arms=[a^side for a in split(cases)]
            base=OUT/f's{j}'
            mine=base.with_suffix(f'.{side}.vote')
            e.use(j)
            if not mine.exists():save(mine,e.vote(cases,side))
            votes=[wait(base.with_suffix(f'.{z}.vote')) for z in [0,1]]
            choices=decide(cases,*votes,past)
            target=base.with_suffix(f'.{side}.prior')
            if not target.exists():save(target,choices)
            for z in [0,1]:
                assert wait(base.with_suffix(f'.{z}.prior'))==choices
            stamp('precommitted',j,len(cases),sum(r['R'] for r in choices))
            steps=[]
            for t in range(0,len(cases),W):
                file=base.with_suffix(f'.{side}.{t}.part')
                if not file.exists():
                    part=rollout(sim,e,j,t,cases[t:t+W],arms[t:t+W])
                    save(file,part)
                data=load(file)
                assert [r['arm'] for r in data['rows']]==arms[t:t+W]
                steps.append(data['steps'])
                stamp('stage',j,'pairs on this device',min(t+W,len(cases)),len(cases))
            completed=[]
            for t in range(0,len(cases),W):
                ab=[wait(base.with_suffix(f'.{z}.{t}.part'))['rows'] for z in (0,1)]
                for row,a,b in zip(choices[t:t+W],*ab,strict=True):
                    completed.append(paired(row,a,b))
            assert len(completed)==len(cases)
            past+=completed
            save(base.with_suffix(f'.{side}.complete'),dict(steps=sum(steps),n=len(cases)))
            stamp('paired',j,len(completed))
    finally:sim.close()
    assert len(past)==274
    stamp('stages finished')

if __name__=='__main__':main()
