"""Post hoc first invalid action classification, for runs retaining private generations."""
from pathlib import Path
from collections import Counter
from advice import _track
import re,json

def reason(states,x):
    s=states[x['idx']]
    z=x['errors'][0]['text'].rsplit('Action:',1)[-1].strip(' \n*"' + chr(39)+chr(96)).lower().split('\n')[0]
    if not z.startswith(('move ','put ')):return 'other'
    obj,dest=s['goal'].split()[2],s['goal'].split()[-1].rstrip('.')
    _,delivered,held,*_=_track(s['steps'],s['menu'])
    prev={k:v for k,v in delivered.items() if k.startswith(obj+' ') and v.startswith(dest+' ')}
    assert len(prev)==1 and held not in prev
    k,v=next(iter(prev.items()))
    def has(name):return bool(re.search(r'(?<!\w)'+re.escape(name)+r'(?!\w)',z))
    if not has(v):return 'other_container'
    if not has(held):return 'earlier_item' if has(k) else 'other_item'
    if not re.match(r'^(?:move|put) '+re.escape(held)+r' (?:to|in/on|on|in|into) '+re.escape(v)+r'\b',z):return 'other_syntax'
    if 'go to '+v not in s['menu']:return 'no_direct_trip'
    if any(a.startswith(('move '+held+' ','put '+held+' ')) and a.endswith(' '+v) for a in s['menu']):return 'alternate_syntax'
    return 'direct_place_not_available'

def classify(root=Path('.')):
    states=json.loads((root/'panel.json').read_text())
    out={}
    for net in ('r3','base'):
        for cue in 'NTCG':
            for j in range(0,80,8):
                z=json.loads((root/'output'/(net+cue+str(j)+'.json')).read_text())
                for x in z['invalid']:
                    if len(x['errors'])!=2 or states[x['idx']]['done']!=1:continue
                    tag=net+'_'+cue+('_sampled' if x['rep'] else '_greedy')
                    out.setdefault(tag,Counter())[reason(states,x)]+=1
    return out

if __name__=='__main__':print(json.dumps(classify()))
