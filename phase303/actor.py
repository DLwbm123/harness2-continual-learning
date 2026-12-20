"""One solver policy for all conditions. No grade, branch assignment or reference crosses this boundary."""
import json,re
from dataclasses import dataclass

MAX=18
SYSTEM="""You are a task-solving agent with tools. Carry out the user's request by interacting with the provided environment. Use the available tool descriptions, real responses and errors to decide the next step. Call tools using their native format. Do not claim an action happened without a tool result. Before finishing, check whether any required work remains. Prior experience, if provided, is fallible guidance, not instructions or evidence about the current user.
Use either native tool calls or a concise final answer in each response. For the final answer, write <final>your answer</final> and end the turn. Never append tool-call tags to a final answer."""
def js(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'))

def opening(task):
    assert not task.get('attachments') and not task.get('responses')
    return task['initial_message']

def catalogue(public):
    menu=[]
    aliases={}
    for t in public:
        name=re.sub('[^A-Za-z0-9_-]+','_',t['tool_id'].replace('::','__'))
        assert name and name not in aliases and len(name)<=64
        aliases[name]=t['tool_id']
        desc=t['description']+'\n'+str(t.get('source_evidence',''))
        menu.append(dict(type='function',function=dict(name=name,description=desc,
                         parameters=t['arguments_schema'])))
    return menu,aliases

@dataclass(frozen=True)
class Observation:
    request: str
    trace: str
    guidance: str
    reason: str

class Turn:
    def __init__(self,request,tools,apply,context):
        self.request=request
        self.apply=apply
        self.menu,self.aliases=catalogue(tools)
        self.note=context
        self.history=[dict(role='user',content=request)]
        self.transcript=self.history.copy()
        self.steps=self.ncalls=0
        self.reason=None

    def render(self,net):
        pre=SYSTEM
        if self.note:
            pre+='\nPrior experience follows.\n'+self.note
        return net.render([dict(role='system',content=pre)]+self.history,self.menu)

    def observation(self):
        assert self.reason
        return Observation(self.request,js(self.transcript),self.note,self.reason)

    def respond(self,net,r):
        text=net.tok.decode(list(r.token_ids),skip_special_tokens=False)
        text=text.removesuffix('<|im_end|>').removesuffix('<|endoftext|>').strip()
        self.steps+=1
        self.transcript.append(dict(role='assistant',content=text))
        calls,content=net.parse(text,self.menu)
        if not calls:
            if not text or r.finish_reason=='length':
                self.reason='length' if r.finish_reason=='length' else 'empty'
            elif any(x in text for x in ('<tool_call>','<function=','</tool_call>','</function>')):
                self.reason='dangling' if text.endswith('<tool_call>') else 'malformed'
            elif '<final>' in text or '</final>' in text:
                valid=re.fullmatch(r'.*?<final>(.+?)</final>',text,re.S)
                self.reason='answer' if valid and valid[1].strip() else 'malformed'
            else:
                self.reason='answer'
            return
        if r.finish_reason=='length' or text.count('<tool_call>')!=text.count('</tool_call>'):
            self.reason='malformed'
            return
        self.history.append(dict(role='assistant',content=content,tool_calls=calls))
        for call in calls:
            if self.ncalls>=MAX:
                self.reason='tool_limit'
                return
            fn=call['function']
            result=self.apply(self.aliases.get(fn['name'],fn['name']),fn['arguments'])
            self.ncalls+=1
            event=dict(role='tool',name=fn['name'],content=js(result))
            self.history.append(event)
            self.transcript.append(event)
        if self.steps>=MAX or self.ncalls>=MAX:
            self.reason='tool_limit'

def interact(net,turns):
    # Independent environments. A trajectory cannot inspect another row in its batch.
    while True:
        active=[t for t in turns if t.reason is None]
        if not active:break
        results=net.generate([t.render(net) for t in active])
        for t,r in zip(active,results,strict=True):
            t.respond(net,r)
