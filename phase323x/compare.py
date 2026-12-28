"""Equal weight within problem, task, and source update. Do not count a prefix as a task."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
import json

ARMS='LJPN'
def avg(data):
    xs=[v for v in data if v is not None]
    return mean(xs) if xs else None

def contrast(records,left,right,tag,view=0):
    a,b=ARMS.index(left),ARMS.index(right)
    blocks=defaultdict(list)
    changes=Counter()
    for r in records:
        k=r['update'],r['target'],r['scene']
        diff=r['o'][a]-r['o'][b]
        valid=r['cmd'][a]!=-1 and r['cmd'][b]!=-1
        changes.update(paired=1,changed=int(r['cmd'][a]!=r['cmd'][b]),gain=int(diff>0),loss=int(diff<0),
                       unavailable=int(not valid))
        if tag=='matched' and not valid:continue
        if tag=='margin':diff=r['scores'][a][view]-r['scores'][b][view]
        if tag=='order':diff=int(r['scores'][a][view]>0)-int(r['scores'][b][view]>0)
        blocks[k].append(diff)
    bytask=defaultdict(list)
    for (j,t,s),values in blocks.items():bytask[j,t].append(mean(values))
    matrix={f'{j}>{t}':mean(v) for (j,t),v in bytask.items()}
    source=sorted({r['update'] for r in records})
    def estimate(which):
        return avg(avg(mean(v) for (src,t),v in bytask.items() if j==src and which(j,t)) for j in source)
    return dict(all=estimate(lambda j,t:True),earlier=estimate(lambda j,t:j>t),
                later=estimate(lambda j,t:j<t),omit={j:estimate(lambda src,t:src!=j) for j in source},
                matrix=matrix,counts=changes)

def analyze(data):
    corpus=data['corpus']['cases']
    parts={p['stage']:p for p in data['parts']}
    records=[]
    for r in data['rows']:
        i=r['i']
        j=r['update']
        assert j!=corpus[i]['stage']
        scores=[x['other'][i] for x in parts[j]['read']]
        records.append(dict(r,target=corpus[i]['stage'],scene=corpus[i]['scene'],scores=scores))
    assert len({(r['update'],r['i'],r['h']) for r in records})==len(records)
    # Use a constant-zero synthetic comparator for absolute values.
    absolute={}
    for side,k in enumerate(ARMS):
        absolute[k]=contrast([dict(r,o=[r['o'][side],0,0,0]) for r in records],'L','J','all')['all']
    checks={}
    table={}
    for left,right in [('P','J'),('P','L'),('P','N'),('J','L'),('N','L')]:
        name=left+'-'+right
        fn=lambda seq,*opts:contrast(seq,left,right,*opts)
        item=fn(records,'all')
        flows=[fn([r for r in records if r['h']==h],'all')['all'] for h in (0,1)]
        # Margins are evaluated once only. Both output streams have the same input bank.
        subset=[r for r in records if r['h']==0]
        supplemental={}
        for idx,key in enumerate(('direct','reason')):
            supplemental[key]=fn(subset,'margin',idx)
            supplemental[key+'_order']=fn(subset,'order',idx)
            supplemental[key+'_fit']={j:mean(x[idx]-y[idx] for x,y in zip(p['read'][ARMS.index(left)]['train'],
                    p['read'][ARMS.index(right)]['train'],strict=True)) for j,p in parts.items()}
        table[name]=dict(raw=item,streams=flows,matched=fn(records,'matched'),**supplemental)
        if left=='P':checks[name]=all(x>1.e-10 for x in flows)
    main=table['P-J']['raw']
    checks['spread']=min(main['omit'].values())>1.e-10
    checks['age']=min(main['earlier'],main['later'])>1.e-10
    checks['active']=bool(sum(p['details']['basis_changed'] for p in parts.values())
                          and table['P-N']['raw']['counts']['changed'])
    return dict(pass_local=all(checks.values()),checks=checks,absolute=absolute,table=table,
                missing={x:sum(r['cmd'][a]<0 for r in records) for a,x in enumerate(ARMS)})

if __name__=='__main__':
    base=Path(__file__).resolve().parent/'recorded'
    z=analyze(json.loads((base/'summary.json').read_text()))
    (base/'comparison.json').write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
    print(z['pass_local'],z['absolute'],z['checks'])
