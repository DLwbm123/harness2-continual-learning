"""Lock a pilot on native train only. Keep every game from a problem directory in one pool."""
import json, random
from pathlib import Path
from collections import defaultdict

TYPES=['pick_and_place_simple','pick_clean_then_place_in_recep','pick_heat_then_place_in_recep',
       'pick_cool_then_place_in_recep','look_at_obj_in_light','pick_two_obj_and_place']
SEED=30941
def build():
    base=Path('data/json_2.1.1/train')
    pools=defaultdict(lambda:defaultdict(list))
    for p in sorted(base.glob('*/*/game.tw-pddl')):
        kind=p.parent.parent.name.split('-')[0]
        pools[kind][p.parent.parent.name].append(str(p.relative_to(base)))
    assert set(pools)==set(TYPES)
    rand=random.Random(SEED)
    data=[]
    for kind in TYPES:
        groups=list(pools[kind].values())
        rand.shuffle(groups)
        keep=[rand.choice(g) for g in groups[:44]]
        assert len(keep)==44
        data.append({'family':kind,'fit':keep[:24],'probe':keep[24:30],'held':keep[30:]})
    return data
if __name__=='__main__':
    pages=build()
    out=Path('cohort.json')
    if out.exists(): assert json.loads(out.read_text())==pages
    else: out.write_text(json.dumps(pages,indent=1))
    print('locked',len(pages),'families, 144 fit / 36 non-updating retention / 84 independent transfer')
