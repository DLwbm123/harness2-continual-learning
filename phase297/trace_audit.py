"""Post-run aggregate diagnostic of first divergences. Read private traces without exporting content."""
from pathlib import Path
from collections import Counter
import json


def read(file):
    return json.loads(file.read_text())


def trajectory(root,state,key):
    p=root/'record/episodes'/state/(key+'.trace')
    trace=read(p)['result']['messages']
    assert trace[0]['role']=='assistant' and trace[1]['role']=='user'
    return [(m['role'],m.get('content') if i<2 else (m.get('content') or '').strip(),
             tuple((t['name'],json.dumps(t['arguments'],sort_keys=True)) for t in (m.get('tool_calls') or [])))
            for i,m in enumerate(trace)]


def first_mismatch(a,b):
    assert a[:2]==b[:2]
    for x,y in zip(a,b):
        if x==y:
            continue
        if x[0]!=y[0]:
            return 'role_change'
        if x[0]!='assistant':
            return x[0]
        if bool(x[2]) != bool(y[2]):
            return 'tool_or_speech'
        if not x[2]:
            return 'agent_speech'
        if [s[0] for s in x[2]] != [s[0] for s in y[2]]:
            return 'tool_name'
        if x[2]!=y[2]:
            return 'tool_arguments'
        return 'agent_comment'
    return 'length' if len(a)!=len(b) else 'same'


def action_mismatch(a,b):
    """Compare actual ordered tool calls, ignoring prose, timing and generated call IDs."""
    def actions(trace):
        return [pair for role,_,calls in trace if role=='assistant' for pair in calls]
    xs,ys=actions(a),actions(b)
    for (name,args),(other,fields) in zip(xs,ys):
        if name!=other:
            return 'tool_name'
        if args!=fields:
            return 'arguments'
    return 'length' if len(xs)!=len(ys) else 'same'


def record(top,method,tag,change):
    part=top.setdefault(method,{}).setdefault(tag,Counter())
    part['total']+=1
    part[{0:'no_score_change',1:'gain',-1:'loss'}[change]]+=1


TERMINALS={'stop':'###STOP###','transfer':'###TRANSFER###','out_of_scope':'###OUT-OF-SCOPE###'}


def opening_flags(message,row,counts):
    """Only count observable markers. Never change a customer message, outcome or task set."""
    assert message[0]=='user'
    text=(message[1] or '').strip()
    found=[tag for tag,token in TERMINALS.items() if token in text]
    inactive=not row['calls'].get('agent_response')
    assert bool(found)==inactive
    if not inactive:
        return
    assert row['end']=='user_stop' and row['turns']==2 and row['tools']==0
    body=text
    for token in TERMINALS.values():
        body=body.replace(token,'')
    counts.update(found)
    counts.update(no_agent=1,terminal_at_end=int(text.endswith(tuple(TERMINALS.values()))),
                  nonempty_text=int(bool(body.strip())),has_question_mark=int('?' in body),
                  db_failed=int(row['db']==0),success=int(row['ok']))


def analyze(current):
    prev=current.parent/'trial294'
    pair=current.parent/'trial296'
    assert read(current/'output/done1.json')['complete']
    report={}
    for group in ('simple','complex'):
        seed=read(prev/'output'/('seed-'+group+'.json'))['rows']
        fixed=read(current/'output'/('joint-'+group+'.json'))
        free=read(current/'output'/('natural-'+group+'.json'))
        fast=read(current/'output'/('fast-'+group+'.json'))
        results={name:read(pair/'output'/(name+'-'+group+'.json')) for name in ('protected','vanilla')}
        results['fast']=fast
        paths,actions={},{}
        skips=Counter()
        flags={k:Counter() for k in ("shared","natural")}
        for i,x in enumerate(seed):
            key=x['id']
            ref=trajectory(prev,'s1',key)
            baseline=trajectory(current,'n',key)
            assert free['rows'][i]['id']==key
            opening_flags(ref[1],x,flags["shared"])
            opening_flags(baseline[1],free["rows"][i],flags["natural"])
            if ref[:2]==baseline[:2]:
                skips['same_opening']+=1
            if bool(x['calls'].get('agent_response'))!=bool(free['rows'][i]['calls'].get('agent_response')):
                skips['one_side_no_opportunity']+=1
            tag=fixed['route'][key]
            actual={'early':(prev,'s1'),'exact':(current,'n'),'replay':(current,'j')}[tag]
            assert (ref[:2]==baseline[:2])==(tag=='exact') or tag=='early'
            refactor=trajectory(*actual,key)
            assert refactor[:2]==ref[:2]
            for method,data in results.items():
                target=data['route'][key]
                state={'protected':'p2','vanilla':'v1','fast':'f'}[method]
                if target in ('seed','early'):
                    selected=(prev,'s1')
                elif target=='joint':
                    selected=actual
                elif target in ['protected','vanilla']:
                    other=results[target]['route'][key]
                    state={'protected':'p2','vanilla':'v1'}[target]
                    selected={'replay':(pair,state),'early':(prev,'s1'),'exact':(prev,state)}[other]
                else:
                    selected={'replay':(current if method=='fast' else pair,state),'exact':(prev,state)}[target]
                base=trajectory(*selected,key)
                d=first_mismatch(base,refactor)
                assert data['rows'][i]['id']==fixed['rows'][i]['id']==key
                change=fixed['rows'][i]['ok']-data['rows'][i]['ok']
                record(paths,method,d,change)
                record(actions,method,action_mismatch(base,refactor),change)
        for tab in [*paths.values(),*actions.values()]:
            assert sum(r['total'] for r in tab.values())==len(seed)
        report[group]=dict(openers=dict(skips),first_user_flags=flags,first_observed_difference=paths,
                           first_action_difference=actions)
    return report


if __name__=='__main__':
    print(json.dumps(analyze(Path('trial297')),indent=2))
