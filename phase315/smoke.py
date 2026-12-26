"""Synthetic contrast and matched-update checks with a random miniature network."""
from types import SimpleNamespace as NS
import os
import math
from weighting import capture,weights,diagnostics

def sample():
    pieces=['go',' to',' shelf',' drawer',' 1','.',' Action:',' go','look']
    menu=['go to shelf 1','go to drawer 1','look']
    encode={'go to shelf 1':[0,1,2,4],'go to drawer 1':[0,1,3,4],'look':[8]}
    class Token:
        def encode(self,text,**kwargs):
            x=encode[text.strip()].copy()
            if text.startswith(' ') and x[0]==0:x[0]=7
            return x
        def decode(self,ids,**kwargs):return ''.join(pieces[i] for i in ids)
    tok=Token()
    ids=[2,5,6,7,1,2,4]
    lp=[{x:NS(logprob=math.log(.97),rank=1)} for x in ids]
    lp[0]={2:NS(logprob=math.log(.6),rank=1),3:NS(logprob=math.log(.3),rank=2),
           1:NS(logprob=math.log(.1),rank=3)}
    lp[-2][3]=NS(logprob=math.log(.005),rank=9)
    item=NS(token_ids=ids,text=tok.decode(ids),logprobs=lp)
    row=capture(tok,[11,12,13],item,menu[0],menu)
    assert row['first']==3 and len(row['raw'])==7 and row['start']==3
    assert math.isclose(row['competition'][0],.3) and not any(row['competition'][1:])
    assert weights(row,True)[0]>weights(row,False)[0]
    assert weights(dict(row,competition=[0.]*7),True)==weights(row,False)
    row.update(t=0,adv=1.)
    stats=diagnostics([row])
    assert stats['pre_extra']>0 and stats['command_extra']==0 and stats['reweighted']==1
    return row

def matched(row):
    import torch
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from agent import Update
    from devices import physical
    from update import forward,train,snapshot,restore
    torch.manual_seed(81)
    torch.set_num_threads(1)
    cfg=Qwen3Config(vocab_size=64,hidden_size=48,intermediate_size=96,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,head_dim=12,max_position_embeddings=128,
                    pad_token_id=0,bos_token_id=1,eos_token_id=2,attention_dropout=0.)
    net=Qwen3ForCausalLM(cfg).eval()
    net.requires_grad_(False)
    for layer in net.model.layers[-1:]:
        for k in ('q_proj','v_proj'):
            setattr(layer.self_attn,k,Update(getattr(layer.self_attn,k)))
    m=NS(net=net,token=NS(pad_token_id=0),params=[p for p in net.parameters() if p.requires_grad])
    with torch.no_grad():
        logits,y=forward(m,[row])
        row['raw']=logits.log_softmax(-1)[torch.arange(len(y)),y].tolist()
    init=snapshot(m)
    deltas=[]
    for slot in '57':
        os.environ.update(SLOT=slot,LEVEL='0',CUDA_VISIBLE_DEVICES=physical(slot))
        restore(m,init)
        log=train(m,[row],0)
        assert log['update'] and log['change_norm']>0
        deltas.append(snapshot(m))
    assert any(not torch.equal(x,y) for x,y in zip(*deltas,strict=True))

if __name__=='__main__':
    matched(sample())
    print('contrast check passed')
