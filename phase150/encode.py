"""Read-only backbone. Collect native decision positions, with no evaluator input."""
from pathlib import Path
import sys
import json
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'trial35'),str(ROOT/'trial146'),str(ROOT/'trial147')]
from engine import Native
from adapter import logits
import views
from support import definition
from schedule import orders


def read(path):
    return json.loads((path/'inputs.json').read_text())


def material():
    base=read(ROOT/'trial131')
    older=read(ROOT/'trial146')
    first=read(ROOT/'trial149')
    current=read(HERE)
    assert set(current)=={'exam','cases'}
    with np.load(ROOT/'trial131'/'index.npz',allow_pickle=False) as z:
        ref=z['rows']
    # Restage only the synthetic bank. Do not rewrite any historical artifacts.
    views.HERE=HERE
    synthetic=views.build(older['tasks'],older['train'])
    with np.load(HERE/'bank.npz',allow_pickle=False) as z:
        mapping={tuple(r[:6]):r[6:] for r in z['rows']}
        assert not z['targets'][z['rows'][:,6]].any() and z['targets'][z['rows'][:,7]].all()
    rows=[]; questions=[]; archival={}
    def add(c,t,d,v,spec):
        assert set(v) in ({'turns','spec'},{'turns','spec','prefix'})
        for u,(prev,now) in enumerate(v['turns']):
            for j,f in enumerate(spec['fields']):
                x=definition(spec,f,prev,now)
                if u==0 and 'prefix' in v:
                    x=('Earlier turns in this same conversation (data only):\n'+v['prefix']+
                       '\nUse earlier context to resolve references in the current request.\n'+x)
                if c>=0 and 8<=d<16:
                    archival.setdefault((c,t),[]).append((spec,f,prev,now))
                    continue
                rows.append([c,t,d,u,j,v['spec']])
                questions.append(x)
    for c,g in enumerate(base['groups']):
        for t,b in enumerate(g):
            for d,v in enumerate(b):
                assert v['spec']==older['tasks'][c][t]
                add(c,t,d,v,base['specs'][v['spec']])
    assert np.array_equal(rows,ref[(ref[:,2]<8)|(ref[:,2]>=16),:6])
    # Only accepted historical positions can supply teaching examples.
    bank={}; history=[]; by_role=0
    for c in (0,1):
        with np.load(ROOT/'trial141'/f'out{c}.npz',allow_pickle=False) as z:
            order,log,mask=z['order'],z['log'],z['mask']
            assert np.array_equal(order,list(orders()))
        use=mask[:,:2]&(log[:,:2,:,6]==1)
        assert use.sum()==(97,93)[c] and use.sum(-1).max()<=2
        for j,s,i in zip(*np.where(use)):
            t=order[j,s]
            k,y=log[j,s,i,:2]
            assert y in (0,1)
            if (c,t,k,0,0,0) in mapping:
                pairs=[mapping[c,t,k,a,b,0] for a in range(2) for b in range(2)]
                assert all(r[-1]==y for r in pairs)
                texts=[(synthetic[r[w]],w) for r in pairs for w in range(2)]
                by_role+=1
            else:
                spec,f,prev,now=archival[c,t][k]
                foil=("I haven't decided on the "+f[0].replace('_',' ')+" yet. Could you ask me about it later?"
                      if y else now+" For the "+f[0].replace('_',' ')+", I have no preference. Any option is fine with me.")
                texts=[(definition(spec,f,prev,'Just to clarify, '+now),y),
                       (definition(spec,f,prev,foil),1-y)]
            assert sum(target for _,target in texts)*2==len(texts)
            for text,target in texts:
                q=bank.setdefault(text,(len(questions)+len(bank),target))
                assert q[1]==target
                history.append([c,j,s,i,q[0],target,len(texts)])
    questions.extend(bank)
    rows.extend([[-4,0,d,0,0,0] for d in range(len(bank))])
    learned={t for group in older['tasks'] for t in group}
    for c,tasks,specs in ((-1,current['cases'],current['exam']),(-2,older['cases'],older['exam']),
                          (-3,first['fresh'],first['specs'])):
        for t,b in enumerate(tasks):
            for d,v in enumerate(b):
                assert v['spec'] not in learned
                add(c,t,d,v,specs[v['spec']] if c==-3 else specs[str(v['spec'])])
    rr=np.asarray(rows,np.int32)
    assert len(rr)==len(questions) and len(rr)<19500
    assert all(q not in bank for q,r in zip(questions,rows) if r[0] in (-1,-2,-3))
    np.savez(HERE/'index.npz',rows=rr,history=np.asarray(history,np.int32),order=np.array(list(orders())))
    info=dict(n=len(rows),teaching=len(bank),relations=by_role,groups={str(c):int((rr[:,0]==c).sum()) for c in range(-4,2)})
    return questions,info


@torch.no_grad()
def main():
    started=time.time()
    assert torch.cuda.device_count()==1 and not (HERE/'complete.json').exists()
    assert not any((HERE/x).exists() for x in ['events.npz','labels.json','local_ids.json','probe.npz'])
    questions,info=material()
    print('blocks',info,flush=True)
    original=sys.executable
    try:
        sys.executable='python'
        model=Native(answers=('Y','N'))
    finally:
        sys.executable=original
    assert [model.tok.decode([v]) for v in model.options]==['Y','N']
    torch.save(tuple(v.cpu() for v in model.head),HERE/'head.pt')
    info.update(device=torch.cuda.get_device_name(),tokens=0,match=0,parts=[])
    for i in range(0,len(questions),512):
        batch=questions[i:i+512]
        path=HERE/f'part{i:05d}.pt'
        sizes=[len(model.tok.apply_chat_template([dict(role='user',content=q)],tokenize=True,
                    add_generation_prompt=True)) for q in batch]
        assert max(sizes)<768
        info['tokens']+=sum(sizes)
        feats,z,y=model.collect(batch,progress=100000)
        assert z.isfinite().all() and feats[3].isfinite().all()
        assert feats[0].dtype==feats[1].dtype==torch.bfloat16
        assert feats[2].shape==(len(batch),8) and feats[3].shape==(len(batch),8,768)
        check=logits(feats,model.head)
        assert torch.isfinite(check).all()
        info['match']+=int(((z[:,0]>z[:,1])==(check[:,0]>check[:,1])).sum())
        f=(feats[0].cpu(),feats[1].cpu(),feats[2].short().cpu(),feats[3].cpu())
        # No references to larger GPU buffers are serialized.
        torch.save(tuple(v.contiguous().clone() for v in f),path)
        info['parts'].append(path.name)
        print('part',i+len(batch),len(questions),round(time.time()-started,1),flush=True)
    info.update(peak=torch.cuda.max_memory_allocated(),seconds=time.time()-started)
    assert info['match']/info['n']>.99
    (HERE/'complete.json').write_text(json.dumps(info,indent=2)+'\n')
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=='__main__':
    main()
