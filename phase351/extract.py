"""Extract anonymous action indicators from the already collected training-only logs.
Rows contain neither action strings nor model output. The historic credit() defines progress.
"""
from pathlib import Path
import re,sys,json
from copy import deepcopy
from collections import Counter


from credits import attach,aligned_indices
def indicates(state,menu):
    from core import credit
    for a in menu or []:
        # Non-milestone verbs cannot raise the recorded task progress.
        if a.split()[0] not in ('take','move','put','use','clean','heat','cool'):continue
        s=deepcopy(state)
        credit(s,a)
        if s['value']>state['value']:return 1
    return 0

def encode(ep,tokenizer):
    from core import credit
    assert ep['f']==4 and not ep['trigger'] and not any(r['m']for r in ep['rows'])
    s=dict(words=set(re.findall(r'[a-z0-9]+',ep['goal'].lower())),held=None,placed=set(),taken=set(),
           value=0.,changed=set(),evidence=[])
    goal=ep['goal'].strip().rstrip(' .!').split()
    target=goal[goal.index('two')+1];place=goal[-1]
    keep=aligned_indices(ep,tokenizer)
    steps=[];held=None;locations={}
    for i,v in enumerate(ep['steps']):
        act=v['act'];a=act.split()
        assert act in v['menu']
        before=s['value'];f=indicates(s,v['menu'])
        credit(s,act)
        reward=s['value']-before
        paid=reward if v['valid'] else 0.
        assert abs(paid-v['gain'])<1.e-8
        can_place=any(z.split()[0]in ('move','put')and z.split()[-2]==place for z in (v['after']or []))
        needs_open=any(z.split()[0]=='open'and z.split()[-2:]==a[-2:]for z in (v['after']or []))
        carrying=bool(held and held[0]==target)
        goaltype=carrying and a[0]=='go'and a[-2]==place
        right=goaltype and (not locations or tuple(a[-2:])in locations.values())
        wrong=carrying and a[0]in ('move','put')and a[-2]!=place
        if a[0]=='take':
            held=tuple(a[1:3])
            locations.pop(held,None)
        elif a[0]in ('move','put'):
            if carrying and a[-2]==place:locations[held]=tuple(a[-2:])
            held=None
        steps.append([int(round(paid*4)),f,int(i in keep),int(v['valid']),int(goaltype),
                      int(right),int(right and can_place),int(right and needs_open and not can_place),
                      int(wrong),int(round(reward*4)),int(carrying and a[0]=='go'and not goaltype),
                      int(a[0]=='go'),int(a[0]=='open')])
        if i:assert ep['steps'][i-1]['after']==v['menu']
    assert abs(sum(r[0]for r in steps)-4*ep['reward'])<1.e-8
    return [ep['q'],ep['rep'],steps]


def both():
    from tokenizers import Tokenizer
    from pathlib import Path
    root=Path.cwd().parent
    tokenizer=Tokenizer.from_file(str(root/'trial347/model/tokenizer.json'))
    output=[]
    for tag,k in [('R',344),('C',344),('I',347)]:
        for r in range(1,5):
            path=root/f'trial{k}'/'output'/f'group{tag}{r}.json'
            for ep in json.loads(path.read_text()):
                a,b,c=encode(ep,tokenizer)
                stats=attach(ep,tokenizer)
                for row,x in zip(c,stats,strict=True):
                    assert [row[0],row[2],row[3]]==[x['paid_quarters'],x['aligned'],x['valid']]
                    row.extend(x[j]for j in ('start','link','regress','length','reply','live','future','change','potential'))
                output.append([tag,r,a,b,c])
    return dict(fields=['paid_quarters','F','aligned','valid','goal_class','goal_instance','ready','closed',
                        'wrong_place','raw_quarters','other_go','go','open','start','link','regress','length','reply','live','future','change','potential'],episodes=output)
if __name__=='__main__':print(json.dumps(both(),separators=(',',':')))
