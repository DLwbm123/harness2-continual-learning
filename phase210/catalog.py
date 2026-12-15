"""Capture only missing schema-only pairs. No candidate was selected using test data."""
import time
import torch
import numpy as np
from capture import HERE,ROOT,load,new_model,cleanup,done,encode
from source_bank import prepare,schema_examples,MATE,CODE


def main():
    begin=time.time()
    assert torch.cuda.device_count()==1 and not (HERE/'complete.json').exists()
    _,q0,_=prepare()
    with np.load(HERE/'assign.npz') as f,np.load(ROOT/'trial211'/'assign.npz') as old:
        assert (f['stats']==old['stats']).all() and (f['trace']==old['trace']).all()
    previous={v:i for i,v in enumerate(q0)}
    fresh={}
    train=load(ROOT/'trial131')
    codes=sorted({b[0]['spec'] for g in train['groups'] for b in g})
    ids=[]
    for code in codes:
        spec=train['specs'][code]
        roles=[CODE[f[0]] for f in spec['fields']]
        for j,field in enumerate(spec['fields']):
            multi=MATE.get(roles[j]) in roles
            for k,(line,y) in enumerate(schema_examples(spec,field,multi)):
                row=previous.get(line)
                if row is None:
                    row=-1-fresh.setdefault(line,len(fresh))
                ids.append([code,j,k,int(multi),row,y])
    records=np.array(ids,np.int32)
    np.savez_compressed(HERE/'registry.npz',table=records)
    assert len(codes)==9 and len(fresh)>0
    rr=np.array([[-13,0,j,0,0,0] for j in range(len(fresh))],np.int32)
    print('schema',len(ids),len(fresh),flush=True)
    live=new_model()
    check=encode(live,rr,list(fresh),'catalog',strict=True)
    done(begin,train_gt=False,inputs=dict(catalog=check))
    cleanup()


if __name__=='__main__':
    main()
