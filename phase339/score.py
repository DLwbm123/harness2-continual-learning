"""Open terminal verdicts only after every trajectory has been frozen."""
from io328 import *
from replay import replay,ROOT
import re
def delivered(x):
    z=x['last']
    a=z['act']
    if not a.startswith(('move ','put ')) or ' '.join(a.split()[1:3])!=x['item'] or a.split()[-2]!=x['dest']:
        return 0
    loc=' '.join(a.split()[-2:])
    pattern=(r'you (?:move|put|place) (?:the )?'+re.escape(x['item'])+
             r' (?:to|in/on|in|on|into) (?:the )?'+re.escape(loc)+r'\b')
    return int(bool(re.match(pattern,z['obs'].lower())))

def main():
    assert Path('sealed').exists() and Path('evaluated').exists()
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    panel=read('panel.json')
    packs=read('evaluated')['packs']
    assert len(packs)==len(set(packs))==56
    entries=[x for k in packs for x in read(k)['rows']]
    assert len(entries)==432
    rows=[]
    for x in entries:
        row=x['info'];ep=x['episode']
        if row['panel']=='E':
            win=delivered(ep)
        else:
            assert row['panel']=='A' and row['parent']==row['q'] and len(ep['acts'])==row['steps']
            path=ROOT/panel[row['q']]
            assert path.name=='game.tw-pddl' and ROOT.resolve() in path.resolve().parents
            env=textworld.start(str(path),textworld.EnvInfos(won=True,admissible_commands=True),
                                wrappers=[AlfredDemangler(shuffle=False)])
            try:win=replay(env,ep)
            finally:env.close()
        rows.append(dict(row,win=win,win24=int(win and row['steps']<=24)))
        if len(rows)%30==0:log('checked',len(rows))
    save(out('score'),rows)

if __name__=='__main__':main()
