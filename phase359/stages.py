"""Post hoc diagnostics. No new model calls. Decode only the recorded menus and action tokens in training."""
import ast
import json
from pathlib import Path
import re
from tokenizers import Tokenizer
from records import credit
from template import pick

def trajectory(row, goal, tok, spec):
    cut=row['cut']
    assert row['stage'] in (0,1)
    before=[]
    frontier=False
    opportunity=0
    started=0
    hit=0
    miss=0
    could=0
    command_tokens=0
    reply_tokens=0
    carried=0
    n=0
    best=0
    target=goal.strip(' .!').split()
    target=target[target.index('two')+1]
    # The first logged gap is an invalid or unaligned decision. Do not credit later actions.
    for part in row['rows']:
        text=tok.decode(part['p'],skip_special_tokens=False)
        hist=re.findall(r'\[STEP (\d+)\] > ACTION: (.*?) \| OBSERVATION:',text)
        assert all(int(x[0])==i+1 for i,x in enumerate(hist))
        acts=[x[1] for x in hist]
        assert len(acts)>=cut+n
        if len(acts)>cut+n:
            break
        if n:assert acts==before
        elif cut:assert credit(goal,acts)==0
        menu=ast.literal_eval(text.split(spec['parts'][6][1])[-1].split(spec['parts'][8][1])[0])
        assert type(menu)==list and len(menu)>0
        if any(cmd.startswith('take '+target+' ')for cmd in menu):
            frontier=True
        y=tok.decode(part['y'],skip_special_tokens=True)
        action,_=pick(y,menu)
        assert action in menu
        # Count tokens whose decoded span intersects the actual command, only up to the first gap.
        marker=y.rfind('Action:')
        start=y.find(action,marker+7)
        assert marker>=0 and start>=0 and y[start:].strip()==action
        ids=part['y']
        a,b=0,len(ids)
        while a<b:
            mid=(a+b+1)//2
            if len(tok.decode(ids[:mid],skip_special_tokens=True))<=start:a=mid
            else:b=mid-1
        command_tokens+=len(ids)-a
        reply_tokens+=len(ids)
        if best==1 and credit(goal,acts)==1:
            carried+=1
            can=any(cmd.split()[0]in ('move','put')and credit(goal,acts+[cmd])==2 for cmd in menu)
            opportunity+=int(can)
            if action.split()[0]in ('move','put'):
                miss+=int(credit(goal,acts+[action])!=2)
            if can and credit(goal,acts+[action])==2:hit+=1
            if can:could=1
        before=acts+[action]
        v=credit(goal,before)
        if not started and v==1:started=n+1+cut
        best=max(best,v)
        n+=1
    assert n<=row['n']
    gap=int(n<row['n'])
    assert gap==int(row['fallback']+row['unaligned']>0)
    if not gap:assert credit(goal,before)==row['end_level']
    assert not row['clean'] or best==4
    assert best==0 or frontier
    assert hit==int(best>=2)
    return [int(frontier),int(best>=1),int(best>=2),int(best>=3),int(best>=4),row['clean'],row['strict'],gap,int(row['unaligned']>0),n,
            opportunity,hit,miss,could,command_tokens,reply_tokens,started,carried]

def audit(limit=12,completed=()):
    # Full-opening rounds after the common initial batch. Also inspect starts at availability.
    tok=Tokenizer.from_file('model/tokenizer.json')
    spec=json.loads(Path('template.json').read_text())
    paths=json.loads(Path('routesP.json').read_text())
    result={}
    for j in (1,4,5,6,7,8,9,10,11,12):
        if j>limit or str(j) in completed:continue
        result[j]={}
        for k in ('R','P','B','S') if j!=1 else ('R',):
            data=json.loads(Path('output/group'+k+str(j)+'.json').read_text())
            assert len(data)==36
            summaries=[]
            for i,r in enumerate(data):
                q=r['q']
                assert q*4+r['rep']==i
                if r['stage'] not in (0,1):continue
                row=trajectory(r,paths[q]['goal'],tok,spec)
                summaries.append([q,r['rep'],r['stage']]+row)
            result[j][k]=summaries
    return result

if __name__=='__main__':print(json.dumps(audit()))
