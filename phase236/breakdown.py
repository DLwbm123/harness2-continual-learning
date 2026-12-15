"""Post-score diagnostics only. No gate, optimizer or training input depends on these records."""
import json
import numpy as np
from aggregate import REC,IDS
from audit import OUT,OLD,read,references
from errors import codes

TESTS=['UT-P','T-P','AT-P','D-P','D-UT','D-B','B-C','D7-B']


def load_names(folder):
    data=read(folder/'inputs.json')
    return [(data['exam'][str(b[0]['spec'])]['service'],data['exam'][str(b[0]['spec'])]['intent'])
            for b in data['cases']]


def confusion():
    assert (REC/'summary.json').exists() and (REC/'allocation.json').exists()
    data=read(OUT/'initial'/'inputs.json')
    old=read(OUT/'initial'/'local_ids.json')
    ground=references(data,old)
    table={k:np.zeros((2,7,7),dtype=np.int64) for k in TESTS}
    selected=list(dict.fromkeys(n for k in TESTS for n in k.split('-')))
    settings=read(REC/'summary.json')['settings']
    for n in IDS:
        labels=read(OUT/str(n)/'complete.json')['arms']
        indices=[labels.index(k) for k in selected]
        for c in range(2):
            with np.load(OUT/str(n)/f'out{c}.npz') as z:
                tags=codes(z['transfer'][:,:,:,0][:,:,indices],ground)
            with np.load(REC/f's{n}_{c}.npz') as f:
                assert np.array_equal(tags==0,f['transfer'][:,:,:,0][:,:,indices])
            for k in TESTS:
                i,j=[selected.index(v) for v in k.split('-')]
                cells=tags[:,:,j]*7+tags[:,:,i]
                for t in range(2):
                    table[k][t]+=np.bincount(cells[t].ravel(),minlength=49).reshape(7,7)
    result=[]
    for t in range(2):
        item={}
        for k in TESTS:
            m=table[k][t]
            assert m.sum()==3*128*624
            net=(m[1:,0]-m[0,1:])*100/m.sum()
            assert np.isclose(net.sum(),settings[t]['pairs'][k]['new']['mean'])
            item[k]=dict(matrix=m,net=net)
        result.append(item)
    fresh=load_names(OUT/'initial')
    other=load_names(OLD/'once')
    overlap=sorted(set(fresh)&set(other))
    assert len(fresh)==13 and len(other)==20 and len(overlap)==5
    previous=read(REC.parents[1]/'phase210'/'recorded'/'confirmation.json')['settings']
    matched=[]
    for t,q in enumerate(settings):
        effect={}
        for k in ['UT-P','AT-P','T-P']:
            def part(s,tasks):
                values=s['pairs'][k]['new']['each']
                return np.array([values[tasks.index(u)] for u in overlap])
            a,b=part(q,fresh),part(previous[t],other)
            effect[k]=dict(first=a,second=b,first_avg=a.mean(),second_avg=b.mean())
        matched.append(effect)
    return dict(errors=result,common=matched)


if __name__=='__main__':
    info=confusion()
    (REC/'breakdown.json').write_text(json.dumps(info,allow_nan=False,default=lambda v:v.tolist(),
                                                 separators=(',',':'))+'\n')
    for t in (0,1):
        for k in ('UT-P','AT-P','D-P','D-B','D7-B'):
            print(t,k,np.round(info['errors'][t][k]['net'],4))
        print('five shared',[(k,float(np.round(v['first_avg'],4)),float(np.round(v['second_avg'],4)))
                             for k,v in info['common'][t].items()])
