"""Draw action-level controls while preserving the original parent schedule."""
from collections import Counter,defaultdict
from random import Random
SEEDS={'U':35211,'V':35213,'M':35215,'T':35217}

def pool(paths,cases,data,tok):
    index={(v['q'],tuple(u['act']for u in v['prefix'])):v['idx']for v in cases}
    assert len(index)==len(cases)==len(data['rows'])==111
    ids={};slots=defaultdict(list);owners={};occ=Counter()
    for x in paths:
        if 'M'not in x['members']:continue
        q=x['q'];occ[q]+=1
        hist=[]
        for u in x['path']:
            a=u['act'];j=index[q,tuple(hist)]
            assert u['valid']and a in cases[j]['accepted'] and data['rows'][j]['pool']
            hist.append(a);key=j,a
            y=tok.encode(' '+a,add_special_tokens=False).ids
            assert tok.encode('Action: '+a,add_special_tokens=False).ids==tok.encode('Action:',add_special_tokens=False).ids+y
            ids[key]=y;owners[key]=q;slots[q].append(key)
    observed={}
    for x in data['edges']:
        for k,h in [('left','a'),('right','b')]:
            key=x[k],x[h]
            assert ids[key]==x[h+'_ids']and key not in observed and owners[key]==x['q']
            observed[key]=x['q']
    assert len(observed)==86 and len(ids)==118 and sum(occ.values())==12
    assert sum(map(len,slots.values()))==127
    return slots,ids,owners,observed

def reference_schedule(data,source):
    notes=defaultdict(list);events=[]
    for batch in source:
        temp=[]
        for i,a,b,_ in batch:
            x=data['edges'][i]
            for j,m,c in ((x['left'],a,x['a']),(x['right'],b,x['b'])):
                notes[j].append(m);temp.append(((j,c),x['q']))
        assert len(temp)==8
        events.append(temp)
    assert len(events)==96
    return events,notes

def make(tag,data,meta,order):
    slots,ids,owners,chosen=meta
    events,notes=order
    rng=Random(SEEDS.get(tag,35201))
    replacements={}
    if tag in ('M','T'):
        def key(action):return (owners[action],action[1].split()[0]if tag=='T'else '')
        candidates=defaultdict(list)
        for x in sorted(ids):candidates[key(x)].append(x)
        for cell in sorted(candidates):rng.shuffle(candidates[cell])
        for x in sorted(chosen):replacements[x]=candidates[key(x)].pop()
        assert len(set(replacements.values()))==86
    shuffled=defaultdict(list)
    def draw(z,q):
        if tag=='Y':return z
        if tag in ('M','T'):return replacements[z]
        assert tag in ('U','V')
        if not shuffled[q]:
            shuffled[q]=slots[q][:];rng.shuffle(shuffled[q])
        return shuffled[q].pop()
    reason_rng=Random(SEEDS.get(tag,35201)+100)
    it=Counter();extra=defaultdict(list)
    def note(i):
        p=it[i];it[i]+=1
        if p<len(notes.get(i,[])):return notes[i][p]
        if not extra[i]:
            extra[i]=list(range(len(data['rows'][i]['pool'])))
            reason_rng.shuffle(extra[i])
        return extra[i].pop()
    flat=[];batches=[];pairs=[];used=Counter();same_pos=0
    domain={x:j for j,x in enumerate(sorted(ids))}
    for batch in events:
        slot=[];seq=[]
        for y,q in batch:
            x=draw(y,q)
            assert owners[x]==q
            same_pos+=int(x==y)
            i=x[0];k=note(i)
            r=data['rows'][i]
            assert len(r['p'])+len(r['pool'][k]['reason'])+len(ids[x])<=20480
            used[x]+=1
            seq.append((x,k))
            flat.append([q,domain[x],k,int(x in chosen),len(ids[x])])
        for pos in range(0,len(seq),2):
            (a,m),(b,n)=seq[pos:pos+2]
            assert owners[a]==owners[b]
            slot.append((len(pairs),m,n,False))
            pairs.append(dict(left=a[0],right=b[0],a_ids=ids[a],b_ids=ids[b]))
        batches.append(slot)
    assert len(flat)==768
    stats=dict(decisions=len(used),shared_unique=len(set(used)&set(chosen)),
               shared_exposures=sum(used[x]for x in chosen),unchanged=same_pos,
               movement=sum(c for (i,a),c in used.items()if a.split()[0]=='go'),
               tokens=sum(v[-1]for v in flat),schedule=flat)
    return dict(rows=data['rows'],edges=pairs,orders=batches,ref=data),stats

