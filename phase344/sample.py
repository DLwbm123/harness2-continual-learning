"""One actor, one simulator. Only the first step produces consolidation records."""
from io328 import *
import devices
import re
from collections import Counter
from engine import Actor,SamplingParams,pick,segment
from roll import make,send,render,decode
from repair import rescue
from experience import heldout,ARMS,net_for

def commands(e):
    # Re-run every selected trace, recover the initial observation from the original game.
    paths=read('chosen.json')
    ids=read('train.json')
    ss=make(e,[dict(id=ids[v['q']],q=v['q'],rep=0) for v in paths])
    examples={}
    for t in range(max(len(v['path']) for v in paths)):
        acts=[None]*len(ss)
        for i,(s,x) in enumerate(zip(ss,paths,strict=True)):
            if t>=len(x['path']):continue
            step=x['path'][t]
            assert s['goal']==x['goal'] and not s['end'] and s['menu']==step['menu']
            cmd=step['act'];acts[i]=cmd
            assert cmd in s['menu'] and step['valid']
            hist=[z['act'] for z in s['steps']]
            plain=render(e.spec,s['obs'],hist,s['goal'],s['menu'])
            mark=(x['q'],tuple(hist),cmd)
            if mark not in examples:
                examples[mark]=dict(plain=plain,q=x['q'],act=cmd,menu=s['menu'],members=[],
                                   side=int(t>=x['split']))
            r=examples[mark]
            assert r['plain']==plain and r['side']==int(t>=x['split'])
            for branch in x['members']:
                if branch not in r['members']:r['members'].append(branch)
        send(e,ss,acts)
    assert all(s['steps']==v['path'] for s,v in zip(ss,paths,strict=True))
    return [examples[k] for k in sorted(examples)]

def ask_for_reason(t):
    # Teacher has only the *current* action and public history of this exact state.
    plain=t['plain']
    marker='Based on all the information, first think step-by-step'
    assert plain.count(marker)==1
    post=plain[plain.rindex('<|im_end|>'):]
    return (plain.split(marker)[0]+'Explain briefly, in the first person, how the following action can help achieve the original goal: '
            +t['act']+'. Use only what is known at this step. Write one or two sentences as your own next decision, '
            'without mentioning a hint, a proposal, or these instructions. '
            'Do not predict the observation. End on a separate line exactly as follows:\nAction: '+t['act']+'\n'+post)

def pack(e,z,a):
    cmd=pick(a.text,z['menu'])[0]
    if cmd!=z['act'] or a.text.count('Action:')!=1:return
    reason,tail=a.text.split('Action:')
    if len(reason.strip())<8 or tail.strip().splitlines()[0].strip()!=cmd:return
    if re.search(r'\b(?:suggest\w*|hint\w*|recommend\w*|propos\w*|advice|instruct\w*|candidate|feedback|'
                 r'teacher|supplied|assigned|preselected|given action|previously executed)\b',reason,re.I):return
    y=segment(e.tok,a,cmd)
    if not y:return
    for width in range(1,min(len(y),45)+1):
        suffix=e.tok.decode(y[-width:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        if suffix.strip()==cmd:break
    else:return
    p=e.tokens(z['plain'])
    assert len(p)+len(y)<=20480 and 0<width<len(y)
    return dict(q=z['q'],p=p,y=y,width=width,side=z['side'],members=z['members'])

def prepare(e):
    data=commands(e)
    rows={};cost=dict(calls=0,tokens=0)
    for attempt in range(2):
        todo=[i for i,z in enumerate(data) if i not in rows]
        for start in range(0,len(todo),80):
            ix=todo[start:start+80]
            params=[SamplingParams(temperature=(.35,.85)[attempt],top_p=1.,top_k=-1,max_tokens=224,
                                   seed=141000000+3*i+attempt) for i in ix]
            answers=e.generate([ask_for_reason(data[i]) for i in ix],params,'n4')
            for i,ret in zip(ix,answers,strict=True):
                y=ret.outputs[0]
                cost['tokens']+=len(y.token_ids);cost['calls']+=1
                r=pack(e,data[i],y)
                if r:rows[i]=r
    info={}
    for branch in ('C','M'):
        eligible=[s for s in data if branch in s['members']]
        kept=[s for _,s in sorted(rows.items()) if branch in s['members']]
        pairs=lambda samples:set((s['q'],s['side']) for s in samples)
        expected=pairs(eligible)
        parents=sorted({s['q'] for s in eligible})
        assert len(expected)==len(parents)*2
        info[branch]=dict(n=len(eligible),kept=len(kept),parts=len(pairs(kept)),parents=len(parents),
                    coverage=len(kept)/len(eligible),tokens=sum(len(k['y']) for k in kept),
                    actions=sum(k['width'] for k in kept),halves=[sum(z['side']==j for z in kept) for j in (0,1)],
                    ready=pairs(kept)==expected and 4*len(kept)>=3*len(eligible))
        save(out('rows'+branch),kept)
    save(out('corpus'),dict(arms=info,**cost))
    log('coverage',info)

def train(e,turn):
    assert 1<=turn<=4 and not Path('sealed').is_file()
    os.environ['SEEDBLOCK']=str(150000000+turn*1000000)
    items=[(4,q,v,j) for q,v in enumerate(read('train.json')) for j in range(4)]
    assert len(items)==36
    for branch in 'RCM':
        name=net_for(branch,turn-1)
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
            key=160000000+row['idx']*10000+row['rep']*1000+4*t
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
        if key=='prepare':
            assert not Path('sealed').exists()
            prepare(e)
        elif key=='check':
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
