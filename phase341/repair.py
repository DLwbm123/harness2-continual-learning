"""Post-hoc feasibility only. No goals or scores are inputs to the repair."""
from pathlib import Path
from collections import Counter
import json,re

def propose(held, menu, errors):
    if len(errors)!=2 or not held or 'Action:' not in errors[0]['text']:return ''
    cmd=errors[0]['text'].rsplit('Action:',1)[-1].strip(' \n*"\x27\x60').lower().split('\n')[0]
    m=re.fullmatch(r'(?:move|put) ([\w-]+ \d+) (?:to|in/on|on|in|into) ([\w-]+ \d+)[.!]?',cmd)
    if not m or held!=m[1] or cmd in menu:return ''
    if any(a.startswith(('move '+held+' ','put '+held+' ')) and a.endswith(' '+m[2]) for a in menu):return ''
    trip='go to '+m[2]
    return trip if trip in menu else ''

def audit(root):
    from advice import _track
    states=json.loads((root/'panel.json').read_text())
    assert len(states)==80
    ret={}
    for net in ('r3','base'):
        for cue in 'NTCG':
            for j in range(0,80,8):
                z=json.loads((root/'output'/(net+cue+str(j)+'.json')).read_text())
                raw={(x['idx'],x['rep']):x['errors'] for x in z['invalid']}
                for row in z['rows']:
                    s=states[row['idx']]
                    rep=row['rep']
                    tag=f"{net}_{cue}_{s['done']}_{'sampled' if rep else 'greedy'}"
                    c=ret.setdefault(tag,Counter())
                    c['n']+=1
                    c['direct']+=row['toward']
                    c['invalid']+=1-row['valid']
                    c['patched']+=row['toward']
                    if row['valid']:continue
                    _,placed,held,*_=_track(s['steps'],s['menu'])
                    cmd=propose(held,s['menu'],raw[row['idx'],rep])
                    if not cmd:continue
                    assert cmd in s['menu']
                    # Only the retrospective scorer sees goal and previous destination.
                    obj,dest=s['goal'].split()[2],s['goal'].split()[-1].rstrip('.')
                    prev=[v for k,v in placed.items() if k.startswith(obj+' ') and v.startswith(dest+' ')]
                    assert len(prev)==s['done']
                    right=(cmd[6:]==prev[0]) if prev else cmd.split()[-2]==dest
                    c['offered']+=1
                    c['off_target']+=int(not right)
                    c['patched']+=int(right)
    assert sum(c['n'] for c in ret.values())==1920
    return ret

if __name__=='__main__':
    import sys
    sys.path.insert(0,'../trial340')
    print(json.dumps(audit(Path('../trial340'))))
