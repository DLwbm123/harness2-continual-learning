from io328 import *

def heldout():
    assert Path('sealed').is_file()
    ids={'A':read('../trial339/panel.json'),'E':read('../trial331/parts.json')['dev']}
    assert len(ids['E'])==9 and len(ids['A'])==10
    train=read('train.json')
    unique=[t.split('/')[0] for t in train+ids['A']+ids['E']]
    assert len(set(unique))==len(unique)==28
    def room(t):return t.split('/')[0].rsplit('-',1)[-1]
    assert not set(map(room,ids['E'])).intersection(map(room,train))
    return [dict(panel=tag,id=t,q=j,rep=k,idx=i*10+j)
            for i,(tag,seq) in enumerate(ids.items()) for j,t in enumerate(seq) for k in range(3)]

ARMS=['n4','R4','C4','I0','I4']
