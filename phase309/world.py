"""TextWorld subprocess. Expose public feedback and the action menu, not game internals."""
import contextlib, json, os, re, sys
from pathlib import Path
from contextlib import redirect_stdout

with redirect_stdout(sys.stderr):
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

DATA=Path('data/json_2.1.1/train')
def public(state):
    text=re.sub(r'(?i)\*{0,3}\s*you (?:won|lost)[!.]?\s*\*{0,3}', '', state.feedback).strip()
    return [text, sorted(state.admissible_commands)]

def batch(msg):
    if msg['op']=='start':
        for e in envs: e.close()
        envs.clear()
        tasks=[]
        for name in msg['ids']:
            path=DATA/name
            assert path.resolve().is_relative_to(DATA.resolve()) and path.name=='game.tw-pddl'
            env=textworld.start(str(path),textworld.EnvInfos(won=msg['audit'],admissible_commands=True),
                                wrappers=[AlfredDemangler(shuffle=False)])
            envs.append(env)
            st=env.reset()
            tasks.append(public(st))
        return tasks
    assert msg['op']=='step' and len(msg['actions'])==len(envs)
    ans=[]
    for env,act in zip(envs,msg['actions']):
        if act is None:
            ans.append(None)
            continue
        state,_,end=env.step(act)
        # The policy never receives the native scalar reward or the win bit.
        if end:
            ans.append([None, bool(state.won) if audit else None])
        else:
            ans.append([public(state),None])
    return ans

envs=[]
audit=False
if __name__=='__main__':
    for raw in sys.stdin:
        cmd=json.loads(raw)
        if cmd['op']=='start': audit=cmd['audit']
        with redirect_stdout(sys.stderr):
            ans=batch(cmd)
        print(json.dumps(ans),flush=True)
