"""Reuse parsed games, never replies, transitions or model states. Reset before each episode."""
import json, sys, time
from contextlib import redirect_stdout
from collections import Counter, OrderedDict
import backend

class Pool:
    def __init__(self,limit=160):
        self.idle=OrderedDict()
        self.limit=limit

    def start(self,names):
        assert 0<len(names)<=self.limit
        t0=time.monotonic()
        fresh=0
        current=[]
        visible=[]
        counts=Counter()
        for name in names:
            key=(name,counts[name])
            counts[name]+=1
            item=self.idle.pop(key,None)
            if item is None:
                fresh+=1
                path=backend.DATA/name
                assert path.resolve().is_relative_to(backend.DATA.resolve()) and path.name=='game.tw-pddl'
                env=backend.textworld.start(str(path),backend.textworld.EnvInfos(won=False,admissible_commands=True),
                         wrappers=[backend.AlfredDemangler(shuffle=False)])
                initial=backend.public(env.reset())
                item=(env,initial)
                state=initial
            else:
                env,initial=item
                state=backend.public(env.reset())
                if state!=initial:raise RuntimeError('reset changed the visible start')
            self.idle[key]=item
            current.append(item[0])
            visible.append(state)
        assert len({id(e)for e in current})==len(names)
        backend.envs[:]=current
        while len(self.idle)>self.limit:
            _,(env,_)=self.idle.popitem(last=False)
            env.close()
        print('started environments',len(names),fresh,round(time.monotonic()-t0,3),file=sys.stderr,flush=True)
        return visible

    def batch(self,msg):
        assert not msg.get('audit',False)
        if msg['op']=='start':return self.start(msg['ids'])
        return backend.batch(msg)

    def close(self):
        backend.envs.clear()
        for e,_ in self.idle.values():e.close()
        self.idle.clear()

if __name__=='__main__':
    pool=Pool()
    try:
        for line in sys.stdin:
            with redirect_stdout(sys.stderr):answer=pool.batch(json.loads(line))
            print(json.dumps(answer),flush=True)
    finally:pool.close()
