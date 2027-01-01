from pathlib import Path
from collections import Counter
import json
def locate():
    ns={}
    code=Path('../trial330/split.py').read_text().partition('rng=random.Random(33041)')[0]
    assert "assert len(prior)==716" in code and "write_text" not in code
    exec(compile(code,'<identifiers>','exec'),ns)
    prior=set(ns['prior']);room=ns['room'];pool=ns['pool'][5]
    g=lambda s:json.loads(Path('../trial'+s+'.json').read_text())
    parent=lambda s:s.split('/')[0]
    held=set()
    for phase in ['330','337']:
        v=g(phase+'/split')
        for split,cats in v.items():
            prior.update(parent(x)for group in cats for x in group)
            if split=='test':held.update(room(x)for group in cats for x in group)
    for phase in ['331','338','339']:
        parts=g(phase+'/parts')
        prior.update(parent(x)for k in ['train','dev']for x in parts[k])
    prior.update(parent(x)for x in g('339/panel'))
    check=set()
    def allids(v):
        if isinstance(v,str):yield parent(v)
        elif type(v)==list:
            for x in v:yield from allids(x)
        else:raise TypeError(type(v))
    for k in range(341,358):
        for name in ['train','cohort']:
            path=Path('../trial%d/%s.json'%(k,name))
            if path.is_file():
                v=json.loads(path.read_text())
                if name=='train':v=[v]
                check.update(allids(v))
    # The file count is different from the number of task parents.
    # This inventory never reads environment content or changes an allocation.
    hist=Counter(x.parent.parent.name for x in ns['root'].glob('*/*/game.tw-pddl'))
    family=ns['c'][5]['family']
    dual={x for x in hist if x.split('-')[0]==family}
    remaining=dual-(prior|check)
    scope=dict(files=sum(hist.values()),parents=len(hist),two_files=sum(hist[x]for x in dual),
               two_parents=len(dual),after_excluding_parents=len(remaining),
               after_excluding_first_rooms=sum(room(x)not in ns['avoid']for x in remaining))
    counts=Counter()
    for r,items in pool.items():
        for name in items:
            if name not in prior|check:counts[r]+=1
    # No reassignment. This checks which *new* parents are in rooms of a given role.
    now={room(x)for x in allids(g('337/split')['train'])}
    dev=set(allids(g('331/parts')['dev']))
    active_e={room(x)for x in g('331/parts')['train']}
    old_room=set(counts)&held
    extra_room=set(counts)-held
    assert now.isdisjoint(old_room|extra_room)
    def sizes(rooms):
        return [sum(room(v)in rooms and v.split('-')[0]==ns['c'][j]['family']
                   for v in hist.keys()-(prior|check))for j in (0,1,2,3,5)]
    scope.update(train_rooms=len(now),old_eval_rooms=len(old_room),other_rooms=len(extra_room),
                 old_eval_parents=sizes(old_room),other_parents=sizes(extra_room),
                 previous_dev=len(dev),dev_rooms=len(set(map(room,dev))),
                 dev_and_any_train=len(now.intersection(map(room,dev))),
                 dev_and_dual_train=len(active_e.intersection(map(room,dev))))
    return dict(scope=scope,prior=len(prior),additional=len(check-prior),free=sum(counts.values()),rooms=len(counts),
       assigned=sum(counts[r]for r in counts if r in held),unused=sum(counts[r]for r in counts if r not in held),
       unused_rooms=sorted(counts[r]for r in counts if r not in held),
       same_train=sum(counts.get(r,0)for r in set(map(room,g('331/parts')['train']))),
       disjoint=set(map(room,g('331/parts')['train'])).isdisjoint(set(map(room,g('331/parts')['dev']))))
if __name__=='__main__':print(locate())
