"""Small deterministic checks. Never touch an existing plan, environment, model or result."""
from compare import analyze
from interface import expected_prefix,jobs

def controls():
    seq=[(b,h,a) for side in (0,1) for b,h,a in jobs(side)]
    assert len(set(seq))==len(seq)==30
    assert all({h for b,h,a in seq if b==i}=={0,1} for i in range(5))
    for i in range(5):
        for h in (0,1):
            assert {s for s in (0,1) for b,r,a in jobs(s) if b==i and r==h}=={(i+h)%2}
    r=dict(actions=['x','y','z'],point=dict(turn=1,original='y',alt='a'))
    assert expected_prefix(r,'U')==expected_prefix(r,'D')==['x','y']
    assert expected_prefix(r,'V')==['x','a']
    assert expected_prefix(dict(r,point=None),'V')==r['actions']
    raw=dict(decisions=[],grades=[])
    for i in range(40):
        diff=1 if i<8 else -1 if i<16 else 0
        raw['decisions'].append(dict(uid=i,stage=i%6,layout=i//2,difference=diff))
        for h in (0,1):
            for a in 'UVD':
                raw['grades'].append(dict(uid=i,arm=a,h=h,win=int((a=='V')==(diff>0))))
    z=analyze(raw,0)
    assert z['pass_signal'] and z['relative']['U']['direction']['stable_gain']==16
    assert z['totals']['XU']['correct']==80 and z['relative']['U']['change']['pooled']['net']==16
    for row in raw['grades']:
        if row['arm']=='D':row['win']=1
    assert not analyze(raw,0)['pass_signal']
    for row in raw['decisions']:row['difference']=0
    z=analyze(raw,0)
    assert z['relative']['U']['direction']['pooled']['pp'] is None
    assert z['relative']['U']['change']['pooled']['net']==0
    assert z['unchanged']['pooled']['n']==80 and not z['pass_signal']
    print('assignment, direction, control and no-trigger checks passed')

def replay_check():
    import check,review
    from contextlib import ExitStack
    from unittest.mock import patch
    from pathlib import Path
    class Env:
        def send(self,kind,items,audit=False):
            if kind=='start':
                self.audit=audit
                self.i=0
                return [['Your task is to: abc',['x','y']] for _ in items]
            self.i+=1
            return [None if a is None else [None,a=='x' if self.audit else None]
                    if self.i==3 else [['seen',['x','y']],None] for a in items]
    data=dict(rows=[dict(uid=i,goal='abc',actions=['x','y'],menus=[['x','y'],['x','y']],
                         full=['Your task is to: abc','seen','seen'],
                         point=dict(turn=1,original='y',alt='x') if i%2 else None) for i in range(8)])
    group=lambda b:[(i,'demo') for i in range(8)]
    policy=lambda live,m,t:['x' for _ in live]
    with ExitStack() as stack:
        stack.enter_context(patch.object(check,'load',lambda p:data))
        stack.enter_context(patch.object(check,'items',group))
        stack.enter_context(patch.object(review,'items',group))
        for arm in 'UVD':
            z=check.rollout(Env(),policy,0,0,arm)
            assert all(r['actions'][1]==('x' if r['uid']%2 and arm=='V' else 'y') for r in z['rows'])
            with patch.object(review,'load',lambda p:z if str(p).endswith('play') else data):
                assert all(r['win']==1 and r['steps']==3 for r in review.assess(Env(),0,0,arm))
                z['rows'][0]['menus'][2]=[]
                try:review.assess(Env(),0,0,arm)
                except AssertionError:pass
                else:raise AssertionError('unexpected menu accepted')
    print('sealed suffix, terminal grading and corrupt menu checks passed')

if __name__=='__main__':
    controls()
    replay_check()
