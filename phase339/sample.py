"""Paired, fixed-checkpoint probes. No access to any game grade."""
from io328 import *
import devices
import re
from actor import Actor,make,send,render,decode
from prepare import held,form
from turns import replay
from repair import rescue

def expand(goal):
    m=re.fullmatch(r"(?:put|place) (?:a|an|some) ([\w-]+) (?:in/on|on/in|in|on|into|to) (?:the )?([\w-]+)[.!]?",goal.lower())
    assert m, 'unrecognized public single-object directive'
    return f'Find and pick up one {m[1]}, then put it in {m[2]}.'

def batch(e,items,panel,net,cue):
    old=panel=='A'
    ss=make(e,items) if old else replay(e,items)
    pattern=form() if not old else None
    for s in ss:
        alt=expand(s['goal']) if old else pattern.format(s['item'].split()[0],s['dest'])
        assert alt!=s['goal']
        s.update(directive=alt if cue=='Q' else s['goal'],done=False,repairs=0)
    e.cost=[0,0]
    for t in range(50 if old else 6):
        live=[i for i,s in enumerate(ss) if not (s['end'] or s['done'])]
        if not live:break
        req=[];prompts={}
        for i in live:
            s=ss[i];z=items[i]
            acts=[y['act'] for y in s['steps']]
            obs=s['obs'].copy()
            if not acts:obs[0]=obs[0].replace(s['goal'],s['directive'])
            p=render(e.spec,obs,acts,s['directive'],s['menu'])
            assert p==render(e.spec,s['obs'],acts,s['goal'],s['menu']).replace(s['goal'],s['directive'])
            key=(13900000 if old else 14100000)+10000*z['idx']+1000*z['rep']+4*t
            prompts[i]=p
            req.append((s,p,key,False))
        cmds=[None]*len(ss)
        for i,v in zip(live,decode(e,net,req),strict=True):
            if v:cmds[i]=v[0]
        need=[i for i in live if not cmds[i]]
        for i,a in zip(need,rescue(e,ss,need,prompts,net),strict=True):
            cmds[i]=a
            ss[i]['repairs']+=1
        send(e,ss,cmds)
        if not old:
            for i in live:
                if cmds[i].startswith(('move ','put ')):ss[i]['done']=True
        if (t+1)%10==0:log('turn',panel,net,cue,t+1,e.cost)
    rows=[]
    for s,x in zip(ss,items,strict=True):
        n=len(s['steps'])-(0 if old else len(x['prefix']))
        assert 0<n<=(50 if old else 6)
        info=dict(panel=panel,net=net,cue=cue,q=x['idx'],parent=x['q'],rep=x['rep'],steps=n,rescue=s['repairs'])
        if old:
            episode=dict(obs=s['obs'][:n],menus=[z['menu'] for z in s['steps']],
                         acts=[z['act'] for z in s['steps']],ended=s['end'])
        else:
            episode=dict(item=s['item'],dest=s['dest'],last=s['steps'][-1])
        rows.append(dict(info=info,episode=episode))
    return dict(rows=rows,cost=e.cost)

def main():
    config=read('sealed')
    a=[dict(id=x,q=i,idx=i,rep=j) for i,x in enumerate(read('panel.json')) for j in range(3)]
    h=[dict(x,rep=j) for x in held('dev') if x['rep']==0 for j in range(3)]
    assert len(a)==30 and len(h)==24 and len(set(x['q'] for x in h))==5
    e=Actor()
    try:
        packs=[]
        for panel,items in [('A',a),('E',h)]:
            for net in config['nets']:
                for cue in config['cues']:
                    label=panel+net+cue
                    for i in range(0,len(items),8):
                        key=out('batch_'+label+str(i))
                        if not key.exists():save(key,batch(e,items[i:i+8],panel,net,cue))
                        pack=read(key)
                        packs.append(str(key))
                        log('saved',label,i+len(pack['rows']),pack['cost'])
    finally:e.sim.close()
    assert len(packs)==len(set(packs))==56
    assert sum(len(read(k)['rows']) for k in packs)==432
    save('evaluated',dict(at=time.time(),packs=packs))

if __name__=='__main__':main()
