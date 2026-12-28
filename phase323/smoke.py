"""Check order, selection and derivatives on synthetic examples. No benchmark files."""
from types import SimpleNamespace as Obj
from math import isclose
import os
from rules import ARMS,STREAMS,decision,draw,summarize,schedule,order

def policies():
    jobs=[z for s in '57' for z in schedule(s)]
    assert len(set(jobs))==len(jobs)==18 and sum(8 if n==2 else 24 for _,n,_ in jobs)==304
    assert len(set(order()))==24 and max(j for j,q in order()[:8])==1
    z=[dict(idx=i,scene=8+q) for q in (0,1) for i in range(9+q*14)]
    assert len(draw(z,2))==25
    def r(k,s,v,w,o):return dict(policy=dict(U=0,K=k,S=s),verdict=dict(K=v,S=w),o=o)
    batch=[r(0,1,0,-1,[1,0]),r(0,1,0,1,[0,1]),r(1,0,1,0,[0,1]),r(1,0,-1,0,[0,1]),
           r(1,1,0,0,[0,1]),r(1,1,-1,-1,[0,0]),r(0,0,0,0,[0])]
    assert [summarize(k,batch).get('taught',0) for k in ARMS]==[0,2,2,5]
    assert [decision('1',x)['reason'] for x in batch]==['taught','reversion_refuted','taught','conflict',
                                                        'unsure','tie','same']
    assert summarize('1',batch)['withdrawals']==1

def mini():
    import torch
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from agent import Update
    from auxiliary import score,command_logits,derivative
    from update import forward,train,snapshot,restore
    from review import package
    from tokenizers import Tokenizer
    from pathlib import Path
    torch.set_num_threads(1)
    torch.manual_seed(173)
    if Path('model/tokenizer.json').exists():
        tok=Tokenizer.from_file('model/tokenizer.json')
        commands=['go to chair 1','open box 2']
        case=dict(prompts=['Pick a legal command.\n'],commands=commands,menus=[commands])
        pp=package(case,dict(scene=1,idx=0,o=[0,1]),dict(reason='taught',d=1,proposed=1),tok)
        assert tok.decode(pp['cmd'][0]).strip()==commands[1]
    cfg=Qwen3Config(vocab_size=64,hidden_size=48,intermediate_size=96,num_hidden_layers=2,
                   num_attention_heads=4,num_key_value_heads=2,head_dim=12,max_position_embeddings=128,
                   pad_token_id=0,bos_token_id=1,eos_token_id=2,attention_dropout=0.)
    net=Qwen3ForCausalLM(cfg).eval()
    net.requires_grad_(False)
    for layer in net.model.layers[-1:]:
        for k in ('q_proj','v_proj'):setattr(layer.self_attn,k,Update(getattr(layer.self_attn,k)))
    m=Obj(net=net,token=Obj(pad_token_id=0),params=[p for p in net.parameters() if p.requires_grad])
    pairs=[dict(scene=0,prefix=[9,4,5],cmd=[[2,1],[2,4,6]]),
           dict(scene=0,prefix=[3,4,5],cmd=[[5,2,6],[4]]),
           dict(scene=1,prefix=[3,5],cmd=[[2,6],[3,7,6,8]])]
    # Compare the actual serialized gradients to a conventional joint frozen-reference loss.
    sample=score(m,forward,pairs,True)
    g=derivative(m)
    net.zero_grad(set_to_none=True)
    loss=0.
    for pair,(w,ref) in zip(pairs,sample,strict=True):
        a,b=[command_logits(m,forward,pair['prefix'],seq) for seq in pair['cmd']]
        loss+=w*torch.nn.functional.softplus(ref-(a-b))
    loss.backward()
    h=derivative(m)
    assert all(torch.allclose(a,b,atol=1.e-6,rtol=1.e-4) for a,b in zip(g,h,strict=True))
    assert any(v.abs().max()>0 for v in g)
    row=dict(ids=[5,11,6,7,8,9],start=3,t=0,adv=1.,raw=[0.]*3,competition=[0.]*3)
    with torch.no_grad():
        logits,y=forward(m,[row])
        row['raw']=logits.log_softmax(-1)[torch.arange(len(y)),y].tolist()
    init=snapshot(m)
    base=train(m,[row],0,[])
    ref=snapshot(m)
    restore(m,init)
    blend=train(m,[row],0,pairs)
    assert base['update'] and blend['update'] and blend['aux']['pair_norm']>0
    assert 'probe_gain' in blend['aux'] and blend['aux']['probe_gain']>0
    assert blend['aux']['shadow_changed_tensors']>0 and blend['aux']['command_tokens']==15
    assert any(not torch.equal(a,b) for a,b in zip(ref,snapshot(m),strict=True))
    before=snapshot(m)
    skip=train(m,[dict(row,adv=0.)],0,pairs)
    assert not skip['update'] and all(torch.equal(a,b) for a,b in zip(before,snapshot(m),strict=True))
    print('synthetic gradient equivalence, effective update and skip verified')

if __name__=='__main__':
    import sys
    policies()
    if '--rules-only' not in sys.argv:mini()
    print('selection and schedule verified')
