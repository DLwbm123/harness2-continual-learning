"""Frozen executor with explicit capture and optional injection at the final decision."""
import os,sys,time,chat
from pathlib import Path
os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_V1="1",TOKENIZERS_PARALLELISM="false",
                  OMP_NUM_THREADS="4")
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path.cwd()/"trial35"))
from engine import Native,gate_up
from collections import Counter
# Spawn registry helpers by PATH in the active environment.
sys.executable="python"
from vllm import LLM, SamplingParams

class Device(Native):
    def __init__(self):
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk
        self.topk=fused_topk
        self.llm=LLM(model=str(Path("weights").resolve()),dtype="bfloat16",max_model_len=14336,
                     max_num_seqs=16,max_num_batched_tokens=24576,gpu_memory_utilization=.72,
                     enforce_eager=True,enable_prefix_caching=False,enable_chunked_prefill=False,
                     seed=350,disable_log_stats=True)
        self.tok=self.llm.get_tokenizer()
        ids=[self.tok.encode(c,add_special_tokens=False)for c in ("Y","N")]
        assert all(len(t)==1 for t in ids)
        self.options=[t[0]for t in ids]
        self.params=SamplingParams(temperature=0,max_tokens=1,allowed_token_ids=self.options,logprobs=2)
        self.runner=self.llm.llm_engine.model_executor.driver_worker.worker.model_runner
        self.root=self.runner.model
        self.mlp=self.root.model.layers[-1].mlp
        self.norm=self.root.model.norm
        assert len(self.root.model.layers)==48
        self.head=self.norm.weight.detach().clone(),self.root.lm_head.weight.detach()[self.options].clone()
        self.axis=self.head[0].double()*(self.head[1][0].double()-self.head[1][1].double())
        self.w=gate_up(Path("weights"));self.adapter=None;self.returned=[]
        self.cache={};self.gates={};self.stats=Counter()
        print("ready",time.time(),self.options,flush=True)

    def encode(self,s):
        row=chat.encode(self.tok,s) if isinstance(s,tuple) else self.tok.apply_chat_template([{"role":"user","content":s}],tokenize=True,add_generation_prompt=True)
        if len(row)>13700:
            self.stats["trim"]+=1
            row=row[:8200]+row[-5500:]
        return row

    def chunks(self,keys):
        rows=[];size=0
        for key in keys:
            row=self.encode(key)
            if rows and (len(rows)>=16 or size+len(row)>23800):
                yield rows
                rows=[];size=0
            rows.append((key,row));size+=len(row)
        if rows:yield rows

    def generate(self,prompts,cap=152):
        self.stats["requested"]+=len(prompts)
        keys=list(dict.fromkeys(s for s in prompts if (s,cap)not in self.cache))
        for rows in self.chunks(keys):
            outputs=self.llm.generate([{"prompt_token_ids":row}for _,row in rows],
                    SamplingParams(temperature=0,max_tokens=cap),use_tqdm=False)
            for (s,row),o in zip(rows,outputs,strict=True):
                assert o.prompt_token_ids==row
                self.cache[s,cap]=o.outputs[0].text
                self.stats["generated"]+=1;self.stats["input"]+=len(row)
                self.stats["output"]+=len(o.outputs[0].token_ids)
                self.stats["cut"]+=int(o.outputs[0].finish_reason=="length")
        return [self.cache[s,cap]for s in prompts]

    @torch.no_grad()
    def native(self,prompts,adapter=None):
        if not prompts:return []
        self.adapter=adapter;data=[]
        hooks=[self.mlp.gate.register_forward_hook(self.on_router),
               self.mlp.register_forward_hook(self.on_experts),
               self.norm.register_forward_pre_hook(self.on_norm),
               self.norm.register_forward_hook(self.on_output)]
        try:
            # Numerical guard: fixed one-request FP8 prefill, no variable cached suffix.
            for prompt in prompts:
                rows=[(prompt,self.encode(prompt))]
                self.returned.clear()
                outputs=self.llm.generate([{"prompt_token_ids":row} for _,row in rows],self.params,use_tqdm=False)
                got=torch.cat([r[2]for r in self.returned]).tolist()
                # Prefix caching can skip whole KV blocks. Each unchunked suffix must
                # still be in the order in which calls were submitted.
                assert len(self.returned)==1
                ptr=self.runner.query_start_loc.np[:len(rows)+1].tolist()
                assert ptr[0]==0 and ptr[-1]==len(got)
                for j,(_,row) in enumerate(rows):
                    a,b=ptr[j:j+2]
                    assert b>a and got[a:b]==row[-(b-a):],"split or reordered prefill"
                parts=[torch.cat([r[0][k]for r in self.returned]).cpu() for k in range(4)]
                scores=torch.cat([r[1]for r in self.returned]).cpu()
                for j,((s,row),o) in enumerate(zip(rows,outputs,strict=True)):
                    assert o.prompt_token_ids==row
                    y=o.outputs[0].token_ids[0]==self.options[0]
                    data.append((*[p[j].clone()for p in parts],float(scores[j,0]-scores[j,1]),int(y)))
                    self.stats["probe_tokens"]+=len(row)
                    self.stats["prefills"]+=1
        finally:
            for h in hooks:h.remove()
            self.returned.clear();self.adapter=None
        return data

    def features(self,prompts):
        keys=list(dict.fromkeys(s for s in prompts if s not in self.gates))
        if keys:self.gates.update(zip(keys,self.native(keys),strict=True))
        return [self.gates[s]for s in prompts]

    def finish(self):
        print("peak",int(torch.cuda.max_memory_allocated()),dict(self.stats),flush=True)
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
