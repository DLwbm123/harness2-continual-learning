"""Switch from single-token decisions to unconstrained local generations and back."""
from contextlib import contextmanager


@contextmanager
def unlocked(rt):
    rt.returned.clear()
    assert rt.adapter is None and len(rt.handles)==4
    for h in rt.handles:
        h.remove()
    try:
        yield rt.tok.original
    finally:
        rt.handles=[rt.mlp.gate.register_forward_hook(rt.on_router),
                    rt.mlp.register_forward_hook(rt.on_experts),
                    rt.norm.register_forward_pre_hook(rt.on_norm),
                    rt.norm.register_forward_hook(rt.on_output)]


def generate(rt,queries,limit):
    from vllm import SamplingParams
    import time
    t=time.monotonic()
    params=SamplingParams(temperature=0,max_tokens=limit)
    replies=[]
    counts=dict(n=0,tokens_in=0,tokens_out=0,hits=0)
    with unlocked(rt) as tok:
        for i in range(0,len(queries),16):
            ids=[tok.apply_chat_template([dict(role="user",content=q)],tokenize=True,
                                             add_generation_prompt=True) for q in queries[i:i+16]]
            assert all(len(x)+limit<=768 for x in ids)
            out=rt.llm.generate([{"prompt_token_ids":x} for x in ids],params,use_tqdm=False)
            for x,s in zip(ids,out,strict=True):
                assert x==s.prompt_token_ids
                val=s.outputs[0]
                tokens=list(val.token_ids)
                counts["n"]+=1
                counts["tokens_in"]+=len(x)
                counts["tokens_out"]+=len(tokens)
                counts["hits"]+=int(val.finish_reason=="length")
                if tokens and tokens[-1]==tok.eos_token_id:
                    tokens.pop()
                replies.append(tok.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False))
            if not i%256:
                print("free",len(replies),"/",len(queries),flush=True)
    counts["seconds"]=time.monotonic()-t
    return replies,counts
