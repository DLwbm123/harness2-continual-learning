"""A paired handoff after a confirmed pickup, without environment grades."""
from io328 import *
import devices
import re
from roll import Actor,make,send,decode,render,plain,develop
from prepare import held,form

def replay(e,items):
    ss=make(e,items)
    for t in range(max(len(x['prefix']) for x in items)):
        send(e,ss,[x['prefix'][t]['act'] if t<len(x['prefix']) else None for x in items])
    for s,x in zip(ss,items,strict=True):
        assert s['steps']==x['prefix'] and not s['end']
        assert s['goal'].split()[2]==x['item'].split()[0]
        s.update(done=False,ok=False,rows=[],direct=False,item=x['item'],dest=s['goal'].split()[-1].rstrip('.'))
    return ss

def batch(e,items,net,project,training,pattern):
    assert training or not project
    ss=replay(e,items)
    for t in range(6):
        req=[]
        pos=[]
        for i,s in enumerate(ss):
            if s['done'] or s['invalid'] or s['end']:continue
            row=items[i]
            p=plain(e,s)
            q=p
            if project:
                goal=pattern.format(s['item'].split()[0],s['dest'])
                q=render(e.spec,s['obs'],[v['act'] for v in s['steps']],goal,s['menu'])
                assert p.replace(s['goal'],goal)==q and p!=q
            key=(6320000 if training else 7320000)+row['idx']*1000+row['rep']*100+4*t
            req.append((s,q,key,project))
            pos.append((i,p))
        if not req:break
        acts=[None]*len(ss)
        for (i,p),v in zip(pos,decode(e,net,req),strict=True):
            s=ss[i]
            if not v:
                s['invalid']=True
                continue
            act,y=v
            acts[i]=act
            if t==0:
                s['direct']=act.startswith(('go to ','open ','move ','put ')) and act.split()[-2]==s['dest']
            if project:s['rows'].append(dict(p=e.tokens(p),y=y,c=e.tokens('Action: '+act)))
        send(e,ss,acts)
        for i,a in enumerate(acts):
            if a is None:continue
            s=ss[i]
            if not a.startswith(('move ','put ')):continue
            s['done']=True
            if ' '.join(a.split()[1:3])!=s['item'] or a.split()[-2]!=s['dest']:continue
            loc=' '.join(a.split()[-2:])
            expected=(r'you (?:move|put|place) (?:the )?'+re.escape(s['item'])+
                      r' (?:to|in/on|in|on|into) (?:the )?'+re.escape(loc)+r'\b')
            s['ok']=bool(re.match(expected,s['steps'][-1]['obs'].lower()))
    results=[]
    for s,x in zip(ss,items,strict=True):
        extra=s['steps'][len(x['prefix']):]
        results.append(dict(q=s['q'],idx=x['idx'],rep=x['rep'],direct=s['direct'],ok=s['ok'],
                            invalid=s['invalid'],n=len(extra),rows=s['rows'],steps=extra,
                            usable=bool(s['rows']) and all(v['y'] for v in s['rows'])))
    return results

def main():
    training=not Path('sealed').exists()
    e=Actor()
    e.cost=[0,0]
    try:
        if Path('full').exists():
            assert not training
            for net in dict.fromkeys(read('sealed').values()):
                if not out('review'+net).exists():develop(e,net,read('parts.json')['dev'])
            return
        items=held('train' if training else 'dev')
        pattern=form() if training else None
        nets={'N':'r3','G':'r3'} if training else read('sealed')
        for k,net in nets.items():
            tag=('fit' if training else 'dev')+k
            if out(tag).exists():continue
            results=[]
            for j in range(0,len(items),8):
                key=out(tag+str(j))
                if not key.exists():
                    save(key,batch(e,items[j:j+8],net,k=='G',training,pattern))
                results+=read(key)
                log('checked',tag,len(results),sum(z['ok'] for z in results),e.cost)
            save(out(tag),results)
    finally:e.sim.close()

if __name__=='__main__':main()
