"""One-device FP8 backend for exactly the same action and retrieval interfaces as phase300."""
from pathlib import Path
import os
import sys
import subprocess
import torch
from previous import Player, Policy as BasePolicy

class Policy(BasePolicy):
    revision = '30b-a3b-fp8'

    def __init__(self):
        sys.executable = 'python'
        assert os.environ['CUDA_VISIBLE_DEVICES']=='4' and torch.cuda.device_count()==1
        target = subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=uuid',
                                          '--format=csv,noheader'],text=True).strip()
        prop=torch.cuda.get_device_properties(0)
        assert target.lower().removeprefix('gpu-')==str(prop.uuid).lower().removeprefix('gpu-')
        assert 'Qwen3-Coder-30B-A3B-Instruct-FP8' in Path("weights/README.md").read_text()
        assert os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING')=='0'
        from vllm import LLM, SamplingParams
        self.engine=LLM(model='weights',dtype='bfloat16',max_model_len=16384,
                        max_num_seqs=1,max_num_batched_tokens=16384,
                        gpu_memory_utilization=.62,enforce_eager=True,
                        enable_prefix_caching=False,enable_chunked_prefill=False,
                        generation_config='vllm',seed=300,disable_log_stats=True)
        runner=self.engine.llm_engine.model_executor.driver_worker.worker.model_runner
        self.net=runner.model
        self.dim=self.net.config.hidden_size
        assert self.dim==2048 and self.net.config.num_experts==128
        self.tok=self.engine.get_tokenizer()
        digits=[self.tok.encode(str(n),add_special_tokens=False) for n in range(10)]
        assert all(len(t)==1 for t in digits) and len(set(t[0] for t in digits))==10
        self.head=self.net.lm_head.weight[[t[0] for t in digits]].float()
        assert self.head.shape==(10,self.dim) and self.head.isfinite().all()
        self.opts=SamplingParams(temperature=0.,max_tokens=1,detokenize=False)
        self.calls=self.tokens=0
        self.cache={}
        print('ready',target,'memory MiB',torch.cuda.memory_allocated()//2**20,flush=True)

    def hidden(self,ids):
        # The generated token is discarded. The previous action rule reads the final
        # normalized hidden states directly, including every position for mean pooling.
        assert 0<len(ids)<16384
        seen=[]
        def capture(layer, args, out):
            # Final RMSNorm returns (normalized hidden states, residual).
            seen.append(out[0] if isinstance(out,tuple) else out)
        handle=self.net.model.norm.register_forward_hook(capture)
        selected=[]
        def check_last(layer,args):
            selected.append(args[1])
        check=self.net.logits_processor.register_forward_pre_hook(check_last) if self.calls==0 else None
        try:
            res=self.engine.generate([dict(prompt_token_ids=ids)],self.opts,use_tqdm=False)
        finally:
            handle.remove()
            if check is not None: check.remove()
        assert len(res)==1 and len(seen)==1 and seen[0].shape==(len(ids),self.dim), (
            len(ids),[tuple(x.shape) for x in seen])
        if self.calls==0:
            assert len(selected)==1 and torch.equal(selected[0][-1],seen[0][-1])
            print('checked final hidden',seen[0].shape,flush=True)
        self.calls+=1
        self.tokens+=len(ids)
        return seen[0]
