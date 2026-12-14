"""Local private-data evaluator. Accept only sealed, audited predictions."""
from pathlib import Path
from collections import defaultdict
import sys
import json
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'runs'/'phase150'
PUB=HERE/'recorded'
sys.path.insert(0,str(HERE.parent/'phase137'))
from evaluate import answers,check
from select_rows import read,key
from schedule import orders

OLD=(32,32,32,32,32,24,24,16)
FIRST=(4,28,12,26,14,14,35,5,38,1)


def get(d,name):
    return json.loads((d/(name+'.json')).read_text())


def sealed():
    for n in (150,151,152):
        assert (OUT/str(n)/'exit1').read_text().strip()=='0'
    info=get(OUT/'151','complete')
    assert info['arms']==list('ABCD') and info['streams']==128
    assert info['sealed']<get(OUT/'152','budget')['start']
    audit=get(OUT/'152','complete')['records']
    assert len(audit)==8 and {r['arm'] for r in audit}==set(range(4))
    assert all(r['nonzero']>0 and r['different']/r['checks']<.001 and r['live_different']/r['live']<.02 for r in audit)
    with np.load(OUT/'150'/'index.npz') as z:
        rows,h,order=z['rows'],z['history'],z['order']
    assert np.array_equal(order,list(orders())) and (rows[h[:,4],0]==-4).all()
    items=[]
    for c in (0,1):
        with np.load(OUT/'151'/f'out{c}.npz') as z:
            x={k:z[k] for k in z.files}
        assert np.array_equal(x['order'],order)
        with np.load(OUT.parent/'phase140'/'141'/f'out{c}.npz') as z:
            expected=z['mask'][:,:2]&(z['log'][:,:2,:,6]==1)
        assert np.array_equal(x['counts'],expected.sum(-1))
        actual=np.zeros_like(expected,int)
        seen=h[h[:,0]==c]
        np.add.at(actual,tuple(seen[:,1:4].T),1)
        assert np.array_equal(actual>0,expected) and (actual[tuple(seen[:,1:4].T)]==seen[:,6]).all()
        assert np.array_equal(x['norms'][...,0]>0,x['counts']>0) and (x['norms'][...,2]<1.e-7).all()
        sigma,energy,r,p,ok=x['diag'].transpose(4,0,1,2,3)
        valid=(sigma>1.e-10)&(energy>0)&(r>=0)&(p>1.e-8)
        assert np.array_equal(valid,ok) and (sigma[...,0]>=sigma[...,1]).all()
        keep=np.full_like(x['keep'],-1)
        for ix in zip(*np.where(valid.any(-1))):
            keep[ix]=max(np.flatnonzero(valid[ix]),key=lambda k:((r[ix]+p[ix])[k],energy[ix][k]))
        assert np.array_equal(keep,x['keep'])
        for name,code in (('transfer',-1),('second',-2),('first',-3),('final',c),('post',c)):
            pos=rows[(rows[:,0]==code)&((rows[:,2]>=24) if code>=0 else True)]
            a=x[name]
            assert a.shape==(64,4,len(pos)) and a.dtype==bool
            assert (a[(x['counts']==0).all(1)]==a[(x['counts']==0).all(1),:1]).all()
            no=(keep<0).all((1,2))
            assert (a[no,0]==a[no,3]).all()
        items.append(x)
    assert np.array_equal(items[0]['base'],items[1]['base'])
    return rows,items


def segments(folder):
    data=get(folder,'inputs')
    locs=get(folder,'local_ids')
    requests=defaultdict(list)
    truth=[[None]*len(task) for task in locs]
    for t,task in enumerate(locs):
        for d,(i,j,s,h) in enumerate(task):
            requests[i].append((j,s,h,t,d))
    for i,queries in requests.items():
        docs=read(f'dialogues_{i:03d}')
        for j,s,h,t,d in queries:
            turns=docs[j]['turns']
            spec=data['exam'][str(s)]
            v=data['cases'][t][d]
            assert v['spec']==s
            if folder==OUT:
                prefix='\n'.join(('Assistant: ' if u%2 else 'User: ')+a['utterance']
                                 for u,a in enumerate(turns[:h-1]))[-1200:]
                assert prefix==v['prefix']
            y=[]
            for k,(prev,now) in enumerate(v['turns']):
                u=h+k*2
                assert now==turns[u]['utterance'][:700] and prev==turns[u-1]['utterance'][:700]
                frames=[a for a in turns[u]['frames'] if a['service']==spec['service']]
                assert len(frames)==1
                z=frames[0]['state']['slot_values']
                y.append([bool(z.get(f)) for f,_ in spec['fields']])
            truth[t][d]=np.array(y,bool)
    return truth


def hits(pred,pos,truth,offset):
    idx=0
    out=[]
    pad=max(map(len,truth))
    for t,task in enumerate(truth):
        tags=[[t,d+offset,i,j] for d,y in enumerate(task) for i,j in np.ndindex(y.shape)]
        assert np.array_equal(pos[idx:idx+len(tags),1:5],tags)
        out.append(check(pred[...,idx:idx+len(tags)],task,pad))
        idx+=len(tags)
    assert idx==pred.shape[-1]==len(pos)
    return np.stack(out,axis=-2)


def main():
    rows,items=sealed()
    source=OUT.parent/'phase131'
    prev=OUT.parent/'phase146'
    past=[(source,'train_ids')]+[(OUT.parent/f'phase{n}','local_ids') for n in (131,134,137,140,143,146)]
    past.append((prev/'first','local_ids'))
    ids=[(i,j) for path,label in past+[(OUT,'local_ids')] for task in get(path,label) for i,j,*_ in task]
    assert len(set(ids))==len(ids)==1579+220+177+432
    training=get(source,'inputs')['groups']
    seen={b[0]['spec'] for g in training for b in g}
    test=get(OUT,'inputs')['cases']
    assert len(test)==27 and set(map(len,test))=={16}
    assert not seen.intersection(b[0]['spec'] for b in test)
    assert not {key(v) for b in test for v in b}.intersection(key(v) for g in training for b in g for v in b)
    # Open evaluator state only after all predictions, weak gates and splits are verified.
    old,_=answers(source,'groups',OLD,2,24)
    first,_=answers(prev/'first','fresh',FIRST,1,0)
    groups=[('transfer',-1,segments(OUT)),('second',-2,segments(prev)),('first',-3,first[0])]
    PUB.mkdir(exist_ok=True)
    for c,x in enumerate(items):
        record={k:x[k] for k in ('order','counts','keep','diag','norms')}
        cursor=0
        for name,code,y in groups:
            pos=rows[rows[:,0]==code]
            pred=np.concatenate([x[name],np.broadcast_to(x['base'][cursor:cursor+len(pos)],(64,1,len(pos)))],1)
            record[name]=hits(pred,pos,y,0)
            cursor+=len(pos)
        assert cursor==len(x['base'])
        pos=rows[(rows[:,0]==c)&(rows[:,2]>=24)]
        for name in ('final','post'):
            record[name]=hits(x[name],pos,old[c],24)
        record['old0']=hits(x['old0'],pos,old[c],24)
        np.savez_compressed(PUB/f'group{c}.npz',**record)
        print(c,'operation-macro',100*record['transfer'].mean((0,2,3)))
    print('independent record IDs',len(ids),'no overlap, all predictions sealed')


if __name__=='__main__':
    main()
