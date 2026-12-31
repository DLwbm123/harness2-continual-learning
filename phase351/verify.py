"""Recompute command signs from anonymized pre-study indicators with Python 3.10+."""
from pathlib import Path
import json,math
from compare import analyze
from response import report
from byquestion import byquestion

root=Path(__file__).resolve().parent
data=json.loads((root/'active.json').read_text())
target=json.loads((root/'recorded/diagnostic.json').read_text())
def check(x,y):
    if isinstance(y,dict):
        assert set(x)==set(y)
        for k in y:check(x[k],y[k])
    elif isinstance(y,list):
        for a,b in zip(x,y,strict=True):check(a,b)
    elif isinstance(y,float):
        assert math.isclose(x,y,rel_tol=1.e-10,abs_tol=1.e-12)
    else:assert x==y

runs={'paid':{},'raw':{'raw':True},'prefix':{'stop':True}}
answer=dict(original={k:analyze(data,**kwargs)for k,kwargs in runs.items()},
            alternatives={k:report(data,k)for k in ('chain','noF','live')},
            by_question=byquestion(data))
check(json.loads(json.dumps(answer)),target)
print('historical decision counts',answer['original']['paid']['totals'])
for k in ('chain','noF','live'):
    entries=answer['alternatives'][k]
    for arm in ('off','real','shuffle'):
        r=entries[arm]['all']['signals']
        print(k,arm,'positive commands', {s:r[s]['net_pos']for s in ('goal_instance','wrong_place','closed')})

stat=json.loads((root/'recorded/credit.json').read_text())
for arm,rows in stat.items():
    assert len(rows)==4
    for idx in (1,4):
        print(arm,'first batches',idx,'n / base positive / combined positive',
              {key:[sum(s[key][n]for s in rows[:idx])for n in ('n','base_pos','net_pos')]
               for key in ('goal','wrong','closed')})
