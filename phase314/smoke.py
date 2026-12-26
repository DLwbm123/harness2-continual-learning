"""Offline tests with an artificial environment and a tiny random model. No benchmark answers."""
import math
import random
from types import SimpleNamespace as NS
from common import N,LIMIT,span,targets,seed
from sample import run as interact

def test_span():
    class Decoder:
        def decode(self,ids,**kwargs):
            return ''.join(parts[i] for i in ids)
    parts=['Some text.',' Action:', ' go', ' to', ' drawer', ' 1', '\n']
    final=NS(text=''.join(parts),token_ids=list(range(len(parts))),logprobs=[{i:NS(logprob=-.1)} for i in range(len(parts))])
    r=span(Decoder(),[771,772],final,'go to drawer 1')
    assert r['ids']==[771,772,0,1,2,3,4,5] and r['start']==4 and len(r['raw'])==4
    parts[5]=' 10'
    final.text=''.join(parts)
    assert span(Decoder(),[771,772],final,'go to drawer 1') is None
    assert len({seed(f,i,t,a) for f in (0,1) for i in range(N) for t in range(LIMIT) for a in range(3)})==2*N*LIMIT*3

def test_targets():
    hist=[[dict(gain=0.) for i in range(N)] for t in range(4)]
    hist[1][0]=None
    hist[2][0]['gain']=.5
    hist[3][4]['gain']=.3
    d={(r['t'],r['i']):r['adv'] for r in targets(hist)}
    assert (1,0) not in d and d[0,0]==0 and d[2,0]>0 and d[2,1]<0
    assert d[0,4]>0 and d[3,4]>d[1,4] and d[3,5]<0
    assert math.isclose(d[0,4]/d[1,4],.9)

def test_environment():
    from unittest.mock import patch
    class Sim:
        def send(self,kind,items,audit):
            assert not audit
            if kind=='start':
                return [('Your task is to: put a cup in cabinet.', ['take cup 1 from table 1','look']) for i in items]
            return [(None,None) for i in items]
    class Engine:
        def draw(self,states,f,t,shadow):
            assert not t
            a=['take cup 1 from table 1','look','look','look']*2
            rows=[dict(ids=[2,3,4],start=2,raw=[-.1]) for _ in a]
            if not shadow:
                a[2]=None
                rows[2]=None
                rows[3]=None
            return a,rows,dict(tokens=10,tries=8,fixed=0)
    with patch('sample.get_scenes',return_value=['s']*8):
        rows,stats,z=interact(Engine(),Sim(),0,1)
    assert len(rows)==6 and stats['eligible_gain']==1 and stats['nonzero']==6
    assert stats['fallback']==stats['unaligned']==1 and z['inherited']['pairs']==7 and z['repeat']['changed']==0

def test_update():
    import torch
    from torch import nn
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from update import train,snapshot,forward
    from agent import Update
    torch.manual_seed(1)
    torch.set_num_threads(1)
    cfg=Qwen3Config(vocab_size=81,hidden_size=48,intermediate_size=96,num_hidden_layers=3,
                    num_attention_heads=4,num_key_value_heads=2,head_dim=12,max_position_embeddings=128,
                    pad_token_id=0,bos_token_id=1,eos_token_id=2,attention_dropout=0.)
    net=Qwen3ForCausalLM(cfg).eval()
    net.requires_grad_(False)
    for layer in net.model.layers[-2:]:
        for name in ('q_proj','v_proj'):
            setattr(layer.self_attn,name,Update(getattr(layer.self_attn,name)))
    m=NS(net=net,token=NS(pad_token_id=0),params=[p for p in net.parameters() if p.requires_grad])
    frozen=net.lm_head.weight.detach().clone()
    for stage in (0,1):
        rng=random.Random(100+stage)
        rows=[]
        for i in range(6):
            ids=[1]+[rng.randrange(3,81) for _ in range(7+i)]
            r=dict(ids=ids,start=len(ids)-2,raw=[0.,0.],adv=(-1.)**i,t=i//2)
            with torch.no_grad():
                gold=net(input_ids=torch.tensor([ids]),use_cache=False).logits[0,-3:-1]
                logits,target=forward(m,[r])
                assert torch.allclose(gold,logits,atol=2e-5)
                r['raw']=gold.log_softmax(-1)[torch.arange(2),target].tolist()
            rows.append(r)
        result=train(m,rows,stage)
        assert result['update'] and result['change_norm']>0 and result['response']['mean_kl']<=.02
        if stage:assert result['carry']['mean_kl']>0
        assert torch.equal(net.lm_head.weight,frozen)
    no=snapshot(m)
    assert not train(m,[],1)['update']
    assert all(torch.equal(p,q) for p,q in zip(m.params,no,strict=True))

if __name__=='__main__':
    test_span()
    test_targets()
    test_environment()
    test_update()
    print('offline checks passed')
