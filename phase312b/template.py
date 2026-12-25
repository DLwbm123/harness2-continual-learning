"""Extract string constants from the author's prompt.py. Never imports or runs that file."""
import ast
import json
import sys
from pathlib import Path

REVISION="b94941609c3f6ce1baf7439eac8e86e9f6de973b"

def extract(source):
    module=ast.parse(source)
    static={}
    for node in module.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name in ('system_prompt','prompt_dict'):
                static[name]=ast.literal_eval(node.value)
    fn,=[x for x in module.body if isinstance(x,ast.FunctionDef) and x.name=='get_mem_qwen_prompt']
    choices=[]
    for branch in ast.walk(fn):
        if isinstance(branch,ast.If) and ast.unparse(branch.test)=="reference_knowledge == ''":
            stmt,=branch.body
            assert isinstance(stmt,ast.Assign) and isinstance(stmt.value,ast.JoinedStr)
            choices.append(stmt.value)
    empty,=choices
    segments=[]
    fields=[]
    for chunk in empty.values:
        if isinstance(chunk,ast.Constant):
            assert isinstance(chunk.value,str)
            segments.append([0,chunk.value])
        else:
            assert isinstance(chunk,ast.FormattedValue) and isinstance(chunk.value,ast.Name)
            assert chunk.format_spec is None and chunk.conversion==-1
            fields.append(chunk.value.id)
            segments.append([1,chunk.value.id])
    assert fields==['history_str','game_task','current_state','admissible_commands']
    wrap=static['prompt_dict']['qwen3']
    assert wrap.count('[input]')==1 and '</think>' in wrap
    return {'revision':REVISION,'parts':segments,'outer':wrap,'role':static['system_prompt']}

def render(spec,obs,actions,goal,menu):
    assert spec['revision']==REVISION and len(obs)==len(actions)+1
    if actions:
        h=[f'[STEP {i+1}] > ACTION: {a} | OBSERVATION: {o}' for i,(a,o) in enumerate(zip(actions,obs[1:],strict=True))]
    else:
        h=['> Initial State: '+obs[0]]
    vals=dict(history_str='\n'.join(h),game_task=goal,current_state=h[-1].split('OBSERVATION:')[-1].strip(),
              admissible_commands=list(menu))
    content=''.join(str(vals[x]) if tag else x for tag,x in spec['parts'])
    return spec['outer'].replace('[input]',spec['role']+'\n'+content)

def pick(text,menu):
    """Respect the published Action field. Prefer a complete command over a strict prefix."""
    if 'Action:' not in text:return None,False
    part=text.rsplit('Action:',1)[-1]
    raw=next((c for c in menu if c in part),None)
    if raw is None:return None,False
    exact=part.strip().split('\n')[0].strip().strip(" '\"\x60*").strip()
    if exact in menu:return exact,exact!=raw
    return raw,False

if __name__=='__main__':
    data=extract(Path(sys.argv[1]).read_text() if len(sys.argv)>1 else sys.stdin.read())
    print(json.dumps(data,ensure_ascii=False))
