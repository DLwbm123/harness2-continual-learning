"""Selection is a pure function of solver-visible transcripts and stop reasons."""
import json

def status(v):
    seen=set()
    bad=v['reason']!='answer'
    good=False
    for row in v['visible']:
        if row['role']!='tool':
            continue
        obs=json.loads(row['content'])
        if obs.get('success') is not True or obs.get('error'):
            bad=True
        else:
            good=True
    # Check exact repeated calls after a positive response, including arguments.
    for name,args,success in v['calls']:
        sig=(name,json.dumps(args,sort_keys=True))
        if sig in seen:
            bad=True
        if success:
            seen.add(sig)
    return -1 if bad else (1 if good else 0)

def compare(a,b):
    if a['reason']==b['reason'] and a['visible']==b['visible']:
        return 0
    x,y=status(a),status(b)
    if x*y==-1:
        return (x-y)//2
    return None

def decide(records):
    assert len(records)==36
    results=[]
    for k in [1,2]:
        n=[compare(i['B'],i['C'+str(k)]) for i in records]
        s=[compare(i['D'+str(k)],i['A']) for i in records]
        def summary(a):
            z=sum(i or 0 for i in a)
            return dict(w=a.count(1),l=a.count(-1),ties=a.count(0),
                        unknown=a.count(None),net=z,lower=(z-a.count(None))/len(a))
        results.append(dict(N=summary(n),S=summary(s)))
    def rank(k):
        n,s=(results[k][j]['net'] for j in ('N','S'))
        return (min(n,s),n+s,-k)
    pick=max(range(2),key=rank)
    return dict(choice=1+pick,values=results,lower_positive=all(t['lower']>0 for t in results[pick].values()))
