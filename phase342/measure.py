"""The public report retains aggregates and integer keys, never texts or room IDs."""
if __name__=='__main__':
    import sys
    from pathlib import Path
    for rel in ('phase328','phase329'):
        sys.path.append(str(Path(__file__).resolve().parent.parent/rel))
from io328 import *
from collections import Counter
from statistics import mean
from options import target

def status(v):
    if len(set(v))>1:return 'active'
    return 'zero' if v[0]==0 else 'full' if v[0]==1 else 'flat'

def progress(steps,word,dest):
    held=None;placed={};seen=set();taken=set()
    for z in steps:
        for a in z['menu']:
            if a.startswith('take '+word+' '):seen.add(tuple(a.split()[1:3]))
        w=z['act'].split()
        if w[0]=='take':
            held=tuple(w[1:3]);placed.pop(held,None)
            if w[1]==word:taken.add(held)
        elif w[0] in ('move','put'):
            if held==tuple(w[1:3]) and w[1]==word and w[-2]==dest:placed[held]=tuple(w[-2:])
            held=None
    return dict(seen=len(seen),taken=len(taken),placed=len(placed),
                same=int(max(Counter(placed.values()).values(),default=0)>=2))

def previous():
    table={}
    for i,key in enumerate('ABCDE'):
        src=Path('../trial337' if i==4 else '../trial328')
        episodes=read(src/out('x'+str(i)))
        entries=[]
        for q in range(9 if i==4 else 4):
            xs=[x for x in episodes if x['q']==q]
            assert len(xs)==4
            rewards=[x['reward'] for x in xs]
            goal=xs[0]['goal']
            obj=goal.split()[2] if i==4 else target(goal)
            obs=[progress(x['steps'],obj,goal.rstrip('.').split()[-1]) for x in xs]
            entries.append(dict(q=q,v=rewards,kind=status(rewards),
                          visible=sum(x['seen']>0 for x in obs),took=sum(x['taken']>0 for x in obs)))
        table[key]=entries
    return table

def single(e,room):
    v=e['vals'];cut=e['cut'];steps=e['steps']
    assert all(z['act'] in z['menu'] for z in steps)
    assert 0<=cut<=8 and 0<=v[-1]<=1 and v==sorted(v)
    assert sum(not z['valid'] for z in steps)==e['fallback']
    p=progress(steps,e['word'],e['destination'])
    prefix=progress(steps[:cut],e['word'],e['destination'])
    return dict(block=e['block'],q=e['q'],layout=room,r=e['rep'],arm=e['arm'],
                v=v[-1],at_cut=v[cut],suffix=v[-1]-v[cut],cut=cut,n=len(steps),
                issued=e['offers'],followed=e['followed'],fallback=e['fallback'],
                calls=e['tries'],tokens=e['tokens'],seen_at_cut=prefix['seen'],
                taken_at_cut=prefix['taken'],placed_at_cut=prefix['placed'],**p)

def aggregate(rows):
    return dict(n=len(rows),v=mean(r['v'] for r in rows),full=sum(r['v']==1 for r in rows),
                first=sum(r['placed']>0 for r in rows),
                strict=sum(r['same'] for r in rows),
                clean_strict=sum(r['same'] and not r['fallback'] for r in rows),
                visible=sum(r['seen']>0 for r in rows),picked=sum(r['taken']>0 for r in rows),
                empty=sum(r['v']==0 for r in rows),
                continued=sum(r['suffix']>0 and not r['fallback'] for r in rows),
                actions=sum(r['n'] for r in rows),
                **{k:sum(r[k] for r in rows) for k in ('fallback','issued','followed','tokens','calls')})

def match(plain,new):
    assert [x['r'] for x in plain]==list(range(8))
    assert [x['r'] for x in new]==[6,7]
    assert all((x['block'],x['q'])==(plain[0]['block'],plain[0]['q']) for x in plain+new)
    vals=[x['v'] for x in plain]
    sub=[x['v'] for x in new]
    a,b,h=status(vals),status(vals[:6]+sub),status(vals[:6])
    add=a!='active' and b=='active'
    def helped(x,v):return int(x['v']>v and x['suffix']>0 and x['fallback']==0)
    return dict(block=plain[0]['block'],q=plain[0]['q'],layout=plain[0]['layout'],base=a,kind=b,six=h,
                active=int(b=='active'),original_active=int(a=='active'),
                flat_incomplete=int(a in ('zero','flat')),activated=int(add),lost=int(a=='active' and b!='active'),
                only_worse=int(add and max(sub)<=vals[0]),spoiled_full=int(a=='full' and b!='full'),
                lift_flat=int(a in ('zero','flat') and max(sub)>vals[0]),
                rescue=int(a in ('zero','flat') and any(helped(x,vals[0]) for x in new)),
                paired_clean=sum(helped(x,v) for x,v in zip(new,vals[6:],strict=True)),
                paired_better=sum(x>y for x,y in zip(sub,vals[6:],strict=True)),
                paired_worse=sum(x<y for x,y in zip(sub,vals[6:],strict=True)),
                six_flat_incomplete=int(h in ('zero','flat')),
                natural=int(h in ('zero','flat') and max(vals[6:])>vals[0]),
                offered=int(h in ('zero','flat') and max(sub)>vals[0]),
                group_v_delta=(sum(sub)-sum(vals[6:]))/8,replace_delta=(sum(sub)-sum(vals[6:]))/2)

def total(matches):
    sums={k:sum(r[k] for r in matches) for k in list(matches[0])[6:]}
    for k in ('group_v_delta','replace_delta'):sums[k]/=len(matches)
    for k in ('paired_clean','rescue'):
        for col in ('q','layout'):sums[k+'_'+col]=len({r[col] for r in matches if r[k]})
    return dict(n=len(matches),**sums)

def compute(rows):
    data={(x['block'],x['q'],x['arm'],x['r']):x for x in rows}
    assert len(data)==len(rows)==324
    arm='NTBHFU'
    counts={k:aggregate([r for r in rows if r['arm']==k and r['r']>=6]) for k in arm}
    groups={};effects={}
    for k in arm[1:]:
        results=[]
        for b in range(2):
            for q in range(9):
                results.append(match([data[b,q,'N',j] for j in range(8)],[data[b,q,k,j] for j in (6,7)]))
        groups[k]=results
        effects[k]=dict(blocks=[total(results[:9]),total(results[9:])],pool=total(results))
    h=effects['H']['pool']
    passed=(min(x['paired_clean'] for x in effects['H']['blocks'])>0 and h['paired_clean_q']>=3 and
            h['paired_clean_layout']>=2 and h['replace_delta']>0)
    paired={}
    for fst,snd in ('HF','TB','HU','HT'):
        pairs=[(x,data[x['block'],x['q'],snd,x['r']]) for x in rows if x['arm']==fst]
        changes=[i['v']-j['v'] for i,j in pairs]
        paired[fst+snd]=dict(delta=mean(changes),wins=sum(v>0 for v in changes),losses=sum(v<0 for v in changes),
                             ties=changes.count(0),strict=sum(i['same']-j['same'] for i,j in pairs))
    gate=dict(teach=passed,flat_recovery=h['rescue']>0,
              weight_signal=paired['HF']['delta']>0 and paired['TB']['delta']>0,
              coverage=h['active']/18)
    return dict(counts=counts,effects=effects,paired=paired,gate=gate,groups=groups)

def summarize():
    assert Path('sealed').exists()
    ids=[s.split('/')[0].rsplit('-',1)[-1] for s in read('train.json')]
    labels=[ids.index(x) for x in ids]
    rows=[single(r,labels[r['q']]) for b in [0,1] for r in read(out(str(b)+'all'))]
    return dict(prior=read(out('prior')),rows=rows,**compute(rows))

if __name__=='__main__':
    saved=read(Path(__file__).resolve().parent/'recorded/summary.json')
    check=compute(saved['rows'])
    assert all(saved[k]==v for k,v in check.items())
    print(json.dumps(dict(gate=check['gate'],paired=check['paired'],main=check['effects']['H']),indent=2))
