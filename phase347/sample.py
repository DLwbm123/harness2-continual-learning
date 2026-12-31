"""One actor, one simulator. Four unassisted policy batches followed by frozen, paired evaluation."""
from io328 import *
import devices
from engine import Actor
from roll import make,send,render,decode
from repair import rescue
from experience import heldout,ARMS

def train(e,turn):
    assert 1<=turn<=4 and not Path('sealed').is_file()
    os.environ['SEEDBLOCK']=str(150000000+turn*1000000)
    items=[(4,q,v,j) for q,v in enumerate(read('train.json')) for j in range(4)]
    assert len(items)==36
    for branch in ('I',):
        name=branch+str(turn-1)
        file=out('group'+branch+str(turn))
        if not file.exists():save(file,e.play(items,name,'plain'))
        raw=read(file)
        assert len(raw)==36 and all(z['q']==it[1] and z['rep']==it[3] and not z['trigger']
                  and len(z['rows'])+z['fallback']+z['unaligned']==z['n']
                  and all(not x['m'] for x in z['rows']) for z,it in zip(raw,items,strict=True))
        log('train done',turn,branch,sum(z['n'] for z in raw))

def evaluate(e,net,items):
    assert read('sealed')['nets']==ARMS and net in ARMS
    ss=make(e,items)
    for s in ss:s.update(repairs=[])
    e.cost=[0,0]
    for t in range(50):
        live=[i for i,s in enumerate(ss) if not s['end']]
        if not live:break
        ps={};req=[]
        for i in live:
            s=ss[i];row=items[i]
            ps[i]=render(e.spec,s['obs'],[x['act'] for x in s['steps']],s['goal'],s['menu'])
            key=190000000+row['idx']*10000+row['rep']*1000+4*t
            req.append((s,ps[i],key,False))
        acts=[None]*len(ss)
        for i,z in zip(live,decode(e,net,req),strict=True):
            if z:acts[i]=z[0]
        bad=[i for i in live if not acts[i]]
        for i,c in zip(bad,rescue(e,ss,bad,ps,net),strict=True):
            acts[i]=c
            ss[i]['repairs'].append(t)
        send(e,ss,acts)
        if t in (0,9,19,29,39,49):log('review',net,t+1,len(live),e.cost)
    data=[]
    for s,row in zip(ss,items,strict=True):
        n=len(s['steps'])
        assert n==50 or (0<n<50 and s['end'])
        episode=dict(obs=s['obs'][:n],menus=[z['menu'] for z in s['steps']],
                     acts=[z['act'] for z in s['steps']],ended=s['end'])
        data.append(dict(q=row['q'],rep=row['rep'],net=net,panel=row['panel'],n=n,
                    rescue=s['repairs'],episode=episode))
    return dict(rows=data,cost=e.cost)

def main():
    key=read('job.json')
    e=Actor()
    try:
        if key=='check':
            items=heldout()
            assert len(items)==57
            for name in ARMS:
                path=out('review_'+name)
                if not path.exists():save(path,evaluate(e,name,items))
                assert len(read(path)['rows'])==len(items)
                log('batch sealed',name)
            save('evaluated',dict(n=len(ARMS)*len(items),time=time.time()))
        else:train(e,key)
    finally:e.sim.close()

if __name__=='__main__':main()
