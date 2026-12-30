"""Read terminal verdicts only after all parameters and all seven sets of actions are sealed."""
from io328 import *
from experience import heldout,ARMS
from replay import replay,ROOT
from collections import Counter

def collect():
    assert read('sealed')['nets']==ARMS
    assert read('evaluated')['n']==399
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    import textworld
    items=heldout()
    batches={k:read(out('review_'+k)) for k in ARMS}
    assert len(items)==57 and all(len(v['rows'])==len(items) for v in batches.values())
    result=[]
    current=env=None
    try:
        for i,x in enumerate(items):
            if current!=x['id']:
                if env:env.close()
                path=ROOT/x['id']
                assert path.name=='game.tw-pddl' and path.resolve().is_relative_to(ROOT.resolve())
                env=textworld.start(str(path),textworld.EnvInfos(won=True,admissible_commands=True),
                           wrappers=[AlfredDemangler(shuffle=False)])
                current=x['id']
            loc=[v['id'].split('/')[0].rsplit('-',1)[-1] for v in items]
            for net,batch in batches.items():
                row=batch['rows'][i]
                assert row['net']==net and all(row[key]==x[key] for key in ('q','rep','panel'))
                ep=row['episode']
                assert row['n']==len(ep['acts'])
                win=replay(env,ep)
                goal=ep['obs'][0].rsplit('Your task is to:',1)[1].strip().lower().split()
                target=goal[2] if x['panel']=='E' else ''
                taken=set()
                placed=set()
                for a in ep['acts']:
                    w=a.split()
                    if len(w)<3 or w[1]!=target:continue
                    key=tuple(w[1:3])
                    if w[0]=='take':taken.add(key)
                    if w[0] in ('put','move') and key in taken:placed.add(key)
                result.append(dict(panel=x['panel'],q=x['q'],r=x['rep'],layout=loc.index(loc[i]),
                          net=net,n=row['n'],repairs=len(row['rescue']),win=int(win),
                          clean=int(win and not row['rescue']),took=min(2,len(taken)),put=min(2,len(placed))))
            if (i+1)%9==0:log('replayed',(i+1)*len(ARMS))
    finally:
        if env:env.close()
    assert len(result)==399
    save(out('grade'),dict(rows=result,cost={k:v['cost'] for k,v in batches.items()}))

if __name__=='__main__':collect()
