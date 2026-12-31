"""Assign realized training progress to commands that made it possible.

A target action must actually execute. Credit is shared only over an adjacent
suffix of menu changes, never across a missing action, fallback, another
positive milestone or loss of custody. This is a behavioral auxiliary loss.
"""
from collections import Counter,defaultdict
import math,random,re

def aligned_indices(ep,tok):
    valid=[i for i,s in enumerate(ep['steps']) if s['valid']]
    assert len(valid)==len(ep['rows'])+ep['unaligned']
    if not ep['unaligned']:return valid
    ix=[]
    for row in ep['rows']:
        text=tok.decode(row['p'],skip_special_tokens=False)
        ix.append(max(map(int,re.findall(r'\[STEP ([0-9]+)\] > ACTION:',text)),default=0))
    assert ix==sorted(set(ix)) and set(ix)<=set(valid)
    return ix

def command_start(ids,cmd,tok):
    # Include the leading whitespace when it is part of a token.
    def text(n):return tok.decode(ids[:n],skip_special_tokens=True)
    s=text(len(ids))
    k=s.rfind(cmd)
    assert k>=0 and s.rfind('Action:')>=0 and k>=s.rfind('Action:')+7 and s.rstrip().endswith(cmd)
    prefix=s[:k].rstrip()
    n=len(ids)-1
    while n>0 and len(text(n))>k:n-=1
    if text(n).rstrip()!=prefix:
        # A token that crosses the command boundary is not suitable for a command-only loss.
        return len(ids)
    return n

def live_signals(ep):
    # The same item cannot occupy two places. Merely picking up a previously
    # delivered item is a regression, even though it is legal.
    words=ep['goal'].strip().rstrip(' .!').split()
    obj,dst=words[words.index('two')+1],words[-1]
    def transition(state,cmd):
        held,placed=state
        a=cmd.split()
        if a[0]=='take':
            held=tuple(a[1:3]);placed=placed.copy()
            placed.pop(held,None)
        elif a[0]in ('move','put'):
            if held and held[0]==obj and tuple(a[1:3])==held and a[-2]==dst:
                placed=placed.copy()
                placed[held]=tuple(a[-2:])
            held=None
        return held,placed
    def progress(state):
        held,placed=state
        count=min(2,max(Counter(placed.values()).values(),default=0))
        return 2*count+int(bool(held and held[0]==obj and count<2))
    values=[];available=[];state=(None,{})
    for s in ep['steps']:
        v=progress(state)
        values.append(v)
        available.append(int(any(progress(transition(state,a))>v for a in s['menu']
                       if a.split()[0]in ('take','move','put'))))
        state=transition(state,s['act'])
    values.append(progress(state));available.append(0)
    return [dict(live=v,future=f,change=values[i+1]-v,
                 potential=2*(values[i+1]-v)+available[i+1]-f)
            for i,(v,f) in enumerate(zip(values[:-1],available[:-1],strict=True))]

def trace_credit(trace,kind):
    g=0.;out=[0.]*len(trace)
    for j in range(len(trace)-1,-1,-1):
        z=trace[j]
        if not z['valid'] or not z['aligned'] or not z['length']:
            g=0.;continue
        g=(z['potential']*.5 if kind=='live' else z['change'])+.5*g
        out[j]=g
    return out

def attach(ep,tok):
    assert ep['f']==4 and not ep['trigger'] and not any(r['m']for r in ep['rows'])
    aligned=aligned_indices(ep,tok)
    index=dict(zip(aligned,ep['rows'],strict=True))
    g=ep['goal'].strip().rstrip(' .!').split()
    word,dest=g[g.index('two')+1],g[-1]
    steps=ep['steps']
    active=None;placed={}
    def live():
        together=max(Counter(placed.values()).values(),default=0)
        return 2*min(2,together)+int(bool(active and active[0]==word and together<2))
    v=0;offsets=[]
    for i,s in enumerate(steps):
        a=s['act'].split()
        prev=live()
        if a[0]=='take':
            active=tuple(a[1:3])
            placed.pop(active,None)
        elif a[0]in ('move','put'):
            if active and active==tuple(a[1:3]) and active[0]==word and a[-2]==dest:
                placed[active]=tuple(a[-2:])
            active=None
        fall=int(live()<prev)
        n=0;size=0
        if i in index:
            z=index[i];size=len(z['y'])
            n=size-command_start(z['y'],s['act'],tok)
        edge=int(i+1<len(steps) and steps[i+1]['act']not in s['menu'])
        gain=round(s['gain']*4)
        assert gain in [0,1] and abs(s['gain']*4-gain)<1.e-7
        offsets.append(dict(paid_quarters=gain,valid=int(s['valid']),aligned=int(i in index),start=v,
                       link=edge,regress=fall,length=n,reply=size))
        v+=gain
    assert abs(v-4*ep['reward'])<1.e-7
    for x,w in zip(offsets,live_signals(ep),strict=True):x.update(w)
    return offsets

def spread(trace,protect=True):
    credit=[0.]*len(trace);source=0
    usable=lambda z:z['valid'] and z['aligned'] and z['length']>0
    for t,z in enumerate(trace):
        if not z['paid_quarters'] or not usable(z):continue
        j=t
        while j>0:
            prev=trace[j-1]
            if not usable(prev) or not prev['link'] or prev['paid_quarters']or (protect and prev['regress']):break
            j-=1
        source+=z['paid_quarters']
        for k in range(j,t+1):credit[k]+=z['paid_quarters']/(t-j+1)
    assert abs(sum(credit)-source)<1.e-7
    return credit

def annotate(groups,mode,seed,method='chain'):
    # One group = four continuations of the very same question under the same weights.
    assert mode in ('real','shuffle','flat','off')
    rng=random.Random(seed)
    for q in sorted(groups):
        traces=groups[q]
        assert len(traces)==4
        cells=defaultdict(lambda:defaultdict(list))
        for i,trace in enumerate(traces):
            assert method in ('chain','live','noF')
            mass=spread(trace) if method=='chain' else trace_credit(trace,method)
            total=sum(z['reply'] for z in trace)
            rows=sum(z['aligned'] for z in trace)
            terminal=sum(z['paid_quarters'] for z in trace)
            for j,z in enumerate(trace):
                z.update(aux=0.,credit=mass[j],reply_total=total,rows=rows,terminal=terminal)
                if z['length'] and z['aligned'] and z['valid']:cells[z['start']][i].append(z)
        for key in sorted(cells):
            cell=cells[key]
            if len(cell)<2:continue
            means={i:sum(z['credit'] for z in zs)/len(zs)for i,zs in cell.items()}
            records=[]
            for i,zs in cell.items():
                control=sum(v for j,v in means.items()if i!=j)/(len(means)-1)
                for z in zs:
                    z['aux']=0. if mode=='off' else z['credit']-control
                    records.append(z)
            if mode=='shuffle':
                # Shuffle within episode and pre-step progress. This keeps the
                # mass after episode normalization fixed and removes timing.
                for i in sorted(cell):
                    zz=cell[i];w=[u['aux'] for u in zz]
                    rng.shuffle(w)
                    for u,t in zip(zz,w,strict=True):u['aux']=t
            elif mode=='flat':
                # Same total weight per episode/progress, consistent time allocation.
                for i in sorted(cell):
                    zz=cell[i];m=sum(u['aux']for u in zz)/len(zz)
                    for u in zz:u['aux']=m
    return groups

