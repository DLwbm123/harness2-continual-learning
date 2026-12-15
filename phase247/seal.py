"""Seal 11 stages before any evaluation records are loaded; verify injection on training records."""
import os,sys,time,json
from pathlib import Path
import torch
import torch.nn.functional as F
import fit,encode

work=Path(__file__).parent.resolve()
def path(src,seed,t):return src/f'w{seed}_{t}.pt'

@torch.no_grad()
def check(src,head,states):
    tok,model,native=encode.setup()
    assert head.eps==native['eps'] and torch.equal(native['w'],head.w.cpu().bfloat16())
    # Independent execution of the real FFN, residual addition and final RMS.
    rows=[];width=[]
    for i in range(10):
        d=torch.load(src/f'train{i}.pt',weights_only=True)
        rows.append(d['probe']);width.append(d['k'])
    pos=torch.arange(len(rows),device='cuda'),torch.tensor([len(r)-1 for r in rows],device='cuda')
    inp=torch.nn.utils.rnn.pad_sequence([torch.tensor(r) for r in rows],batch_first=True,padding_value=tok.pad_token_id).cuda()
    data={}
    def capture(m,args):
        data['x']=args[0][pos].clone()
    def inject(m,args):
        h=args[0].float()
        data['h']=h[pos].clone()
        # The untied FP32 low-rank residual is added to the original rounded residual.
        a,b=ab
        h[pos]+=fit.SCALE*((data['x'].float()@a.T)@b.T)
        return (h,)
    handles=[model.model.layers[-1].mlp.down_proj.register_forward_pre_hook(capture),
             model.model.norm.register_forward_pre_hook(inject)]
    try:
        report={}
        for key,ab in states.items():
            y=model.model(input_ids=inp,use_cache=False).last_hidden_state[pos]
            live=F.linear(y.float(),model.lm_head.weight[native['ids']].float())
            replay=head.forward(data['x'],data['h'],ab)
            err=float((replay-live).abs().max())
            arg=sum(int(a[:k].argmax()!=b[:k].argmax()) for a,b,k in zip(live,replay,width))
            report[key]=dict(n=len(rows),error=err,argmax=arg)
            assert err<.0005 and not arg,(key,err,arg)
    finally:
        for h in handles:h.remove()
    return report
def main():
    cfg=json.loads((work/'setup.json').read_text())
    src=work.parent/f"trial{cfg['source']}"/'table'
    assert not list(src.glob('test*.pt'))
    head=fit.Head(src/'head.pt')
    now=time.time()
    logs={};probes={}
    for seed in cfg['seeds']:
        def save(t,states):
            out=path(work,seed,t)
            assert not out.exists()
            torch.save({k:[x.cpu() for x in ab]for k,ab in states.items()},out)
        states,logs[seed]=fit.run(src,seed,save)
        for key in states:probes[f'{seed}-{key}']=states[key]
        (work/'fit.json').write_text(json.dumps(logs))
    probes['O']=fit.initial(cfg['seeds'][0])
    native=check(src,head,probes)
    assert all(not x['argmax'] for x in native.values())
    print('checked',len(native),max(x['error']for x in native.values()),flush=True)
    (work/'complete.json').write_text(json.dumps(dict(cfg=cfg,logs=logs,validation=native,elapsed=time.time()-now)))
if __name__=='__main__':main()
