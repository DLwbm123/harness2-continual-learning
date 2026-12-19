"""Batched first-turn decoding and same-prefix measurement. No external tools."""
from collections import Counter
import json
import time
import torch
from torch.nn import functional as F
from device import Device, PRIVATE, LENGTH, write, read, event


class Engine(Device):
    def __init__(self):
        super().__init__()
        self.runner = self.model.llm_engine.model_executor.driver_worker.worker.model_runner
        self.layer = self.runner.model.logits_processor
        self.dim = self.runner.model.config.hidden_size
        self.width = self.runner.model.config.vocab_size
        self.use = Counter()

    def chat(self, text, instruction=None):
        messages = [] if not instruction else [dict(role="system",content=instruction)]
        messages.append(dict(role='user',content=text))
        return list(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                        enable_thinking=False))

    def run(self, ids, cap, role, logprobs=None):
        assert all(0 < len(s) <= LENGTH-cap for s in ids)
        sampling = self.params(temperature=0.,max_tokens=cap,logprobs=logprobs,seed=29819)
        results = self.model.generate([dict(prompt_token_ids=row) for row in ids],sampling,use_tqdm=False)
        assert len(results)==len(ids)
        summary = dict(role=role,n=len(results),input=sum(map(len,ids)),
                       output=sum(len(r.outputs[0].token_ids) for r in results),
                       truncated=sum(r.outputs[0].finish_reason=='length' for r in results))
        with (PRIVATE/'usage.jsonl').open('a') as f:
            f.write(json.dumps(summary)+'\n')
        return results

    def predict(self, rows, name, note='', weights=None):
        dest = PRIVATE/(name+'.json')
        if dest.exists():
            prev=read(dest)
            assert [p['id'] for p in prev['responses']]==[r['id'] for r in rows]
            return
        prompts = [self.chat(r['prompt']+note) for r in rows]
        counters = torch.zeros(3,device='cuda',dtype=torch.long)
        handle = None
        if weights is not None:
            columns,left,right = [t.to('cuda') for t in weights]
            assert left.shape[0]==self.dim and right.shape[1]==len(columns)
            assert torch.isfinite(left).all() and torch.isfinite(right).all()
            def apply(layer,args,z):
                if not len(z):
                    return z
                h = F.normalize(args[1].float(),dim=1)
                assert len(z)==len(h)
                before = z.argmax(1)
                delta = ((h @ left) @ right).clamp(-2.8,2.8)
                z.index_add_(1, columns, delta.to(z.dtype))
                counters[0].add_(len(z))
                counters[1].add_((z.argmax(1)!=before).sum())
                counters[2].add_((delta.abs().amax(1)>1e-6).sum())
                return z
            handle = self.layer.register_forward_hook(apply)
        try:
            results=self.run(prompts,384,'evaluation')
        finally:
            if handle is not None:
                handle.remove()
        rec=[dict(id=row['id'],text=v.outputs[0].text,stop=v.outputs[0].finish_reason)
             for row,v in zip(rows,results)]
        stats=counters.tolist()
        write(dest,dict(responses=rec,positions=stats[0],flips=stats[1],nonzero=stats[2]))
        event("decoded",batch=name,n=len(rec),flips=stats[1])

    def force(self,prompts,role):
        # Keep the last logits per request, including when prefill crosses a batch boundary.
        data={}
        def hook(layer,args,z):
            if len(z):
                ids = self.runner.input_batch.req_ids
                assert len(z)==len(ids)==len(args[1])
                for i,key in enumerate(ids):
                    data[key]=(F.normalize(args[1][i].float(),dim=0).clone(),z[i].float().clone())
        h=self.layer.register_forward_hook(hook)
        try:
            out=self.run(prompts,1,role)
        finally:
            h.remove()
        assert len(data)==len(prompts)
        xs,zs=zip(*(data[v.request_id] for v in out))
        return torch.stack(xs),torch.stack(zs)
