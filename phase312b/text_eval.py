"""One deterministic local replica per condition. Only the selected command reaches the simulator."""
import json
import os
from pathlib import Path
from measure import add,run,ROLE,OUTPUT
from template import render,pick

class Generate:
    def __init__(self):
        from vllm import LLM,SamplingParams
        from vllm.lora.request import LoRARequest
        self.spec=json.loads(Path('template.json').read_text())
        self.llm=LLM(model='./model',tokenizer='./model',trust_remote_code=False,
                     dtype='bfloat16',max_model_len=20480,tensor_parallel_size=1,
                     gpu_memory_utilization=.66,max_num_seqs=8,enable_prefix_caching=True,
                     max_num_batched_tokens=8192,enable_lora=True,max_lora_rank=8,
                     max_loras=1,seed=31281,enforce_eager=True,disable_log_stats=True,
                     generation_config='vllm')
        self.request=LoRARequest('entry',1,str(Path('entry'+ROLE).resolve()))
        self.params=SamplingParams(temperature=0.,max_tokens=3072)
        # Same synthetic, non-benchmark prompts on both devices, both with and without the adapter.
        tests=['Choose one item from the list. Apple, pear, cup.','Which room is the countertop in?',
               'What do you do when you need to look for something in a closed drawer?']
        q=SamplingParams(temperature=0.,max_tokens=1,logprobs=8)
        def view(req):
            values=self.llm.generate(tests,q,lora_request=req,use_tqdm=False)
            return [{int(k):v.logprob for k,v in x.outputs[0].logprobs[0].items()} for x in values]
        raw=view(None)
        use=view(self.request)
        changes=[abs(d[k]-e[k]) for d,e in zip(raw,use,strict=True) for k in d.keys()&e.keys()]
        assert changes and all(0<=v<100 for v in changes)
        delta=max(changes)
        if ROLE=='D' and delta<1e-5:raise RuntimeError('active adapter not detected')
        if ROLE=='B' and delta>.05:raise RuntimeError('unexpected shift with zero output factors')
        print('verified',ROLE,'warmup delta',round(delta,6),flush=True)
        (OUTPUT/('warm'+ROLE+'.json')).write_text(json.dumps(dict(delta=delta,joint=len(changes))))
    def __call__(self,states,mode,t):
        assert mode=='G'
        out=[None]*len(states)
        menus=[sorted(s['menu']) for s in states]
        pending=list(range(len(states)))
        for attempt in range(5):
            if not pending:break
            prompts=[render(self.spec,states[i]['full'],states[i]['actions'],states[i]['goal'],menus[i]) for i in pending]
            batch=self.llm.generate(prompts,self.params,lora_request=self.request,use_tqdm=False)
            retry=[]
            for i,response in zip(pending,batch,strict=True):
                s=states[i]
                final=response.outputs[0]
                n_input=len(response.prompt_token_ids)
                n_output=len(final.token_ids)
                assert n_input+3072<=20480 and n_output<=3072
                add(s,'inputs',n_input)
                add(s,'outputs',n_output)
                add(s,'tries')
                s['stats']['max_input']=max(s['stats'].get('max_input',0),n_input)
                out[i],fixed=pick(final.text,menus[i])
                add(s,'prefix_fixed',int(fixed))
                if out[i] is None:retry.append(i)
            pending=retry
        for i in pending:
            out[i]=states[i]['draw'].choice(menus[i])
            add(states[i],'fallback')
        return out

if __name__=='__main__':run(Generate(),'G')
