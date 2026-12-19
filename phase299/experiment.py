"""Four ordered blocks. The only prediction outputs used in training are the private drafts."""
import random
import torch
from inputs import assemble, terms, SEED
from engine import Engine
from device import read,write,PRIVATE,OUT,event
from collect import workflow,sample
from learn import Stream,compress,pad


def selections(history,t):
    current=[set(terms(r['q'])) for r in history if r['task']==t and r['role']=='fit']
    pool=[r for r in history if r['task']<t and r['role']=='fit']
    def value(r):
        x=set(terms(r['q']))
        return max(len(x&y)/max(1,len(x|y)) for y in current)
    count=4*t
    return dict(current=[],random=[r['id'] for r in random.Random(SEED).sample(pool,count)],
                similar=[r['id'] for r in sorted(pool,key=value,reverse=True)[:count]])


def predict(e,panels,stage,arms):
    for slot,rows in panels.items():
        completed={}
        for branch,(note,weights) in arms.items():
            name=stage+'_'+branch+'_'+slot
            key=(note,id(weights))
            if key in completed:
                earlier=completed[key]
                rec=read(PRIVATE/(earlier+'.json'))
                rec['reuse']=earlier
                write(PRIVATE/(name+'.json'),rec)
                event('shared',batch=name,other=earlier)
            else:
                e.predict(rows,name,note,weights)
                completed[key]=name


def main():
    torch.set_num_threads(4)
    data,trace=assemble()
    write(PRIVATE/'trace.json',trace)
    event('retrieved',counts={k:len(v) for k,v in data.items()})
    engine=Engine()
    first={k:data[k] for k in ('early','late')}
    final={**first,'new':data['new']}
    predict(engine,final,'b',dict(base=('',None)))
    prior_seq=prior_slow=None
    history=[]
    for t in range(4):
        batch=[r for r in data['train'] if r['task']==t]
        features=sample(engine,batch,t)
        assert {v['id'] for v in features}=={r['id'] for r in batch}
        history.extend(features)
        cols=torch.cat([r['pair'] for r in history]).unique(sorted=True)
        stream=Stream(history,t,prior_slow,cols)
        selected,values,directions=[],[],[]
        if t:
            selected,values=stream.rank()
            installed,directions=stream.screen_delta(selected)
        else:
            installed=stream.plain[-1][0]
        assert len(selected)==4*t
        plain=pad(prior_seq,cols,stream.dim)
        for step in stream.steps:
            plain=stream.advance(plain,step)
        prior_seq=(cols,plain[0])
        prior_slow=(cols,installed)
        seq,sseq=compress(*prior_seq)
        same=torch.equal(installed,plain[0])
        slow,sslow=(seq,sseq) if same else compress(*prior_slow)
        state=dict(positions=len(features),teacher_changes=sum(r['changed'] for r in features),
                   selected=len(selected),candidates=len(values),seq=sseq,slow=sslow,same=same,
                   diff_norm=float((installed-plain[0]).norm()),directions=directions,
                   selected_jointly_valid=sum(v['used'] and v['R']>=0 and v['P']>1e-8 for v in values))
        write(OUT/f'learn{t}.json',state)
        event('learned',block=t+1,chosen=len(selected),accepted=sum(v['used'] for v in directions))
        if t not in (1,3):
            continue
        note=workflow(engine,batch,selected,t)
        arms=dict(seq=('',seq),slow=('',slow),fast=(note,None),joint=(note,slow))
        if t==1:
            predict(engine,first,'m',arms)
        else:
            predict(engine,final,'f',arms)
            controls=selections(data['train'],t)
            extra={a:(workflow(engine,batch,keys,t,a),None) for a,keys in controls.items()}
            predict(engine,{'new':data['new']},'f',extra)
    write(OUT/'done0.json',dict(complete=True))
    event('done')


if __name__=='__main__':
    main()
