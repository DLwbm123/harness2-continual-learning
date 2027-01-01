"""Exercise release from the exact same history and the exclusion of all teacher text."""
from types import SimpleNamespace as V
from pathlib import Path
import ast,re,random
from schedule import N,TRAIN,PLAN,ROUNDS,select,assignment,shuffle,summarize,grouped,label
from measure import support

def credit(goal,commands):
    return sum(c=='take'or c=='move'for c in commands)

def award(s,cmd):
    s['value']+=.25*int(cmd in ('take','move'))

def make(e,items):
    return [dict(goal='put two book in box.',q=r['q'],rep=r['rep'],obs=['Your task is to: put two book in box.'],
                 menu=['go'],end=False,invalid=False,steps=[])for r in items]

def send(e,states,actions):
    for s,act in zip(states,actions,strict=True):
        if act is None:continue
        assert not s['end']and act in s['menu']
        s['steps'].append(dict(act=act))
        s['obs'].append('seen')
        s['end']=level(s)==4
        s['menu']=[{'go':'take','take':'walk','walk':'move','move':'go'}[act]]

def render(spec,obs,history,goal,menu):
    assert 'two'not in goal
    if not history:assert 'two'not in obs[0]
    return menu[0]

def plain(e,s):
    assert 'two'in s['goal'] and len(s['steps'])+1==len(s['obs'])
    return s['menu'][0]

def decode(e,k,req):
    return [(a,None)for s,a,seed,keep in req]

def read(f):
    if f=='train.json':return list(range(9))
    if f=='form.json':return 'put a {} in {}.'
    raise ValueError(f)
def SamplingParams(**opts):return opts
def pick(s,menu):return (s,None)if s in menu else (None,None)
def segment(tokenizer,o,a):return [8,9]

class TestActor:
    spec=tok=None
    def tokens(self,text):return [71]
    def generate(self,prompts,params,k):
        return [V(outputs=[V(text=p,token_ids=[8,9])],prompt_token_ids=[71])for p in prompts]

def inject():
    tree=ast.parse(Path(__file__).with_name('sample.py').read_text())
    fns=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in
         ('guide','level','mark','starting','continuation')]
    exec(compile(ast.Module(body=fns,type_ignores=[]),'sample.py','exec'),globals())

def check():
    inject()
    e=TestActor()
    t,bank=guide(e,'P')
    assert all(x['cuts']==[0,1,2,4]for x in t['choice'])
    n=1
    for stage in (0,1,2,3):
        starts=[dict(q=q,stage=stage,t=[0,1,2,4][stage],rep=0)for q in range(9)]
        batch=continuation(e,n,'P',starts,bank)
        for x in batch:
            assert x['strict']==x['clean']==1
            assert len(x['rows'])==x['n']==8-x['cut']
            assert all(row['p']==[71]and not row['m']for row in x['rows'])
            assert x['reward']==1-x['pre']/4
        assert grouped(summarize(batch,'P',1))['progress']==0
    data={k:[]for k in TRAIN}
    stats={k:[]for k in TRAIN}
    for n in range(1,ROUNDS+1):
        for k in TRAIN:
            guidekey='B'if k=='B'else 'P'
            starts=assignment(k,n,t['choice'],data[guidekey][:n-1])
            batch=continuation(e,n,k,starts,bank)
            for i,z in enumerate(batch):
                z['actual']=.5*float(i%4<1+n%3)
                z['strict']=z['clean']=int(z['actual']>0)
                z['end_level']=4*z['strict']
            for i,z in enumerate(batch):
                j=shuffle(z['q'],n)[i%N]if k=='S'else i%N
                z['reward']=batch[(i//N)*N+j]['actual']
            g=summarize(batch,k,n);data[k].append(g)
            stats[k].append(dict(update=True,mean_kl=0.,active=9,questions=9,
                   tokens=sum(a['targets']for a in g),mode='plain',gates=[],teaching=dict(count=0,norm=0.,scale=0.)))
    agg=support(dict(groups=data,stats=stats,teachers=dict(P=t,B=t,allowed=True)))
    assert all(agg[k]['all']['groups']==ROUNDS*9 for k in TRAIN)
    assert agg['S']['all']['altered']>0 and not agg['P']['all']['altered']
    assert agg['P']['all']['released']==agg['S']['all']['released']>=27
    assert not any(g['t']for g in data['P'][-1])
    print('proper prefixes, continuation masks, group feedback and locked reopening passed')

if __name__=='__main__':check()
