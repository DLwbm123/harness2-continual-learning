"""Three serial passes share the same hard deadline. A retry reuses finished batches."""
from device import HERE, OUT, PRIVATE, read, write, event
from engine import Engine
from collect import sample


def main():
    stage=int((HERE/'mode').read_text())
    assert stage in (0,1,2)
    pool=read(HERE/'inputs.json')
    assert all(set(row)=={'id','task','prompt','role'} for row in pool)
    assert len(pool)==len({r['id'] for r in pool})==272
    assert stage==2 or not (HERE/'feedback.json').exists()
    if stage:
        assert read(OUT/f'done{stage-1}.json')['complete']
    e=Engine()
    training=[[x for x in pool if x['task']==t and x['role']!='eval'] for t in range(4)]
    tests=[[x for x in pool if x['task']==t and x['role']=='eval'] for t in range(4)]
    assert all(len(r)==20 for r in training) and all(len(r)==48 for r in tests)
    if stage==0:
        for t,group in enumerate(tests):
            e.predict(group,f'base{t}')
        for t,group in enumerate(training):
            sample(e,group,t)
    else:
        from learn import evaluate
        key=None if stage==1 else read(HERE/'feedback.json')
        if key is not None:
            assert set(key)=={str(r['id']) for group in training for r in group}
        evaluate(e,training,tests,key)
    write(OUT/f'done{stage}.json',dict(complete=True))
    event('done',stage=stage)


if __name__=='__main__':
    main()
