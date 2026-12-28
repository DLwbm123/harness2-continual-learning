"""Blind proposal lock and two crossed continuation streams, within one experiment clock."""
from pathlib import Path
import time
from common import load,save,OUT,stamp
from decide import Table,nominate,actions
from paths import one_step,follow

def wait(path):
    deadline=int(Path('deadline').read_text())
    while not path.exists():
        if time.time()>=deadline-180:raise TimeoutError('peer stalled')
        time.sleep(1)
    return load(path)

def lock(path,data):
    if path.exists():assert load(path)==data
    else:save(path,data)

def get(role,j,side):
    z=load(OUT/f'{role}{j}.{side}.orig')
    assert z['batch']==(j*2+int(role=='B'))*2+side
    assert z['stats']['eligible']==len(z['rows'])
    return z['rows']

def prepare(split,table,j,tok):
    cases=[]
    for role in ('A','B'):
        if not split[role][j]:continue
        for side in (0,1):
            rows=get(role,j,side)
            paths=split[role][j][side*2:side*2+2]
            cases.extend(nominate(table,rows,paths,tok,role,j,side))
    return cases

def make_jobs(selected,side,stream):
    return [(c,k) for c in selected for k in range(len(c['commands']))
            if (c['rec']['scene']+c['rec']['sample']+k+stream)%2==side]

def execute(side,e,sim):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('model/tokenizer.json')
    split=load(Path('sets.json'))
    t=Table()
    bank=[]
    for j in range(6):
        if j==0:
            t.commit(j,[get('A',j,s) for s in (0,1)],[],tok)
            continue
        cases=prepare(split,t,j,tok)
        frozen=[dict(**c['rec'],commands=list(c['commands'])) for c in cases]
        lock(OUT/f'{j}.{side}.prior',frozen)
        assert wait(OUT/f'{j}.{1-side}.prior')==frozen
        stamp('nominate',j,len(cases))
        local=cases[side::2]
        for offset in range(0,len(local),32):
            chunk=local[offset:offset+32]
            part=OUT/f'{j}.{side}.{offset}.one'
            if not part.exists():
                o,steps=one_step(sim,e.spec,chunk)
                save(part,dict(o=o,steps=steps))
            stamp('replayed',j,offset+len(chunk),len(local))
        out=[None]*len(cases)
        for s in (0,1):
            gathered=[]
            for off in range(0,len(cases[s::2]),32):
                gathered+=wait(OUT/f'{j}.{s}.{off}.one')['o']
            assert len(gathered)==len(cases[s::2])
            out[s::2]=gathered
        info=actions(cases,out)
        lock(OUT/f'{j}.{side}.coded',info)
        assert wait(OUT/f'{j}.{1-side}.coded')==info
        for c,r in zip(cases,info,strict=True):
            if r['sample']>=0:
                assert r['role']=='B'
                bank.append((c,r['o']))
        t.commit(j,[get('A',j,s) for s in (0,1)],[r for r in info if r['role']=='A'],tok)
        stamp('ready',j,len(info),len(bank))
    selected=[x[0] for x in bank]
    known={(c['rec']['scene'],c['rec']['idx']):o for c,o in bank}
    assert len(known)==len(bank)<=128
    for stream in range(2):
        jobs=make_jobs(selected,side,stream)
        for off in range(0,len(jobs),8):
            p=OUT/f'{stream}.{side}.{off}.tail'
            batch=jobs[off:off+8]
            if not p.exists():
                data=follow(sim,e,batch,stream)
                for r in data['rows']:
                    assert known[r['scene'],r['idx']][r['cmd']]==r['o']
                save(p,data)
            actual=load(p)['rows']
            assert [(r['scene'],r['idx'],r['cmd']) for r in actual]==[
                (c['rec']['scene'],c['rec']['idx'],k) for c,k in batch]
            stamp('stream',stream,off+len(batch),len(jobs))
        lock(OUT/f'{stream}.{side}.donepaths',dict(n=len(jobs)))
        wait(OUT/f'{stream}.{1-side}.donepaths')
    stamp('finished both streams')
