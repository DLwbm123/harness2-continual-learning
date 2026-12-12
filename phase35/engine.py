"""Capture a frozen prefill and inject a low rank update on the decision token.
Tested with vLLM 0.10.2 in one eager process. All weights are read only.
"""
import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"]="0"
os.environ["VLLM_USE_V1"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open
from adapter import join

BATCH = 16


def gate_up(path):
    """BF16 auxiliary branch for the last 8 routed SiLU(gate)*up vectors."""
    files = json.loads((path/"model.safetensors.index.json").read_text())["weight_map"]
    result = torch.empty((128,1536,2048),device="cuda",dtype=torch.bfloat16)
    for e in range(128):
        for i,name in enumerate(("gate_proj","up_proj")):
            key=f"model.layers.47.mlp.experts.{e}.{name}.weight"
            with safe_open(path/files[key], framework="pt",device="cpu") as f:
                w = f.get_tensor(key).to("cuda")
            with safe_open(path/files[key+"_scale_inv"], framework="pt",device="cpu") as f:
                scale = f.get_tensor(key+"_scale_inv").to("cuda")
            assert w.dtype == torch.float8_e4m3fn and scale.shape==(6,16)
            block = w.float().view(6,128,16,128)*scale.float()[:,None,:,None]
            result[e,i*768:(i+1)*768].copy_(block.reshape(768,2048))
    return result


class Native:
    def __init__(self, path=Path("weights"), answers=("A","B")):
        from vllm import LLM, SamplingParams
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk
        self.topk = fused_topk
        self.llm = LLM(model=str(path.resolve()), dtype="bfloat16", max_model_len=768,
                       max_num_seqs=BATCH, max_num_batched_tokens=12288, gpu_memory_utilization=0.66,
                       enforce_eager=True, enable_prefix_caching=False, enable_chunked_prefill=False,
                       seed=350,disable_log_stats=True)
        self.tok = self.llm.get_tokenizer()
        tokens = [self.tok.encode(v,add_special_tokens=False) for v in answers]
        assert all(len(t)==1 for t in tokens)
        self.options = [t[0] for t in tokens]
        self.params = SamplingParams(temperature=0,max_tokens=1,allowed_token_ids=self.options)
        self.runner = self.llm.llm_engine.model_executor.driver_worker.worker.model_runner
        self.root = self.runner.model
        self.mlp = self.root.model.layers[-1].mlp
        self.norm = self.root.model.norm
        assert len(self.root.model.layers)==48
        self.head = (self.norm.weight.detach().clone(), self.root.lm_head.weight.detach()[self.options].clone())
        self.w = gate_up(path)
        self.returned = []
        self.adapter = None
        self.handles = [self.mlp.gate.register_forward_hook(self.on_router),
                        self.mlp.register_forward_hook(self.on_experts),
                        self.norm.register_forward_pre_hook(self.on_norm),
                        self.norm.register_forward_hook(self.on_output)]
        print("loaded final sparse layer",self.options,flush=True)

    def on_router(self, layer, args, output):
        runner = self.runner
        n = len(runner.input_batch.req_ids)
        pos = runner.query_start_loc.gpu[1:n+1].long()-1
        self.ends = pos
        # Check token ordering rather than relying on scheduler request numbering.
        self.input_ids = runner.input_ids.gpu[:int(runner.query_start_loc.np[n])].clone()
        x, gate = args[0][pos].contiguous(),output[0][pos].contiguous()
        coeff, ids, _ = self.topk(x,gate,8,True)
        self.ids = ids.long()
        rows = x.repeat_interleave(8,0)
        pair = torch.bmm(self.w.index_select(0,self.ids.flatten()),rows[:,:,None])
        gate,up = pair.squeeze(-1).view(n,8,1536).chunk(2,dim=-1)
        self.z = (F.silu(gate)*up).float()*coeff[:,:,None]

    def on_experts(self, layer,args,output):
        self.main = output[self.ends].clone()
        if self.adapter is not None:
            # Only these positions emit a decision. No later attention layers use them.
            delta = self.adapter(self.ids,self.z)
            output[self.ends] = (self.main.float()+delta).to(output.dtype)
        return output

    def on_norm(self,layer,args):
        self.skip = args[1][self.ends].clone()

    def on_output(self,layer,args,output):
        native = F.linear(output[0][self.ends].float(),self.head[1].float())
        self.returned.append(((self.main,self.skip,self.ids,self.z),native,self.input_ids))

    @torch.no_grad()
    def collect(self,prompts,adapter=None,progress=128):
        results,decisions,logits = [],[],[]
        self.adapter = adapter
        try:
            for first in range(0,len(prompts),BATCH):
                texts = prompts[first:first+BATCH]
                ids = [self.tok.apply_chat_template([{"role":"user","content":p}],
                        tokenize=True, add_generation_prompt=True) for p in texts]
                assert all(0<len(row)<768 for row in ids)
                self.returned.clear()
                requests = [{"prompt_token_ids":row} for row in ids]
                out = self.llm.generate(requests,self.params,use_tqdm=False)
                returned = torch.cat([entry[2] for entry in self.returned]).tolist()
                assert returned==[t for row in ids for t in row], "prefill split or reordered"
                assert [o.prompt_token_ids for o in out]==ids
                for data, scores, _ in self.returned:
                    results.append(data)
                    logits.append(scores)
                decisions.extend(self.options.index(o.outputs[0].token_ids[0]) for o in out)
                if first%progress==0:
                    print("prefill",first+len(texts),"/",len(prompts),flush=True)
        finally:
            self.adapter = None
        cache = join(results)
        assert all(len(t)==len(prompts) for t in cache)
        return cache,torch.cat(logits),torch.tensor(decisions,device="cuda")
