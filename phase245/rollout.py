"""Replayable tool dialogues. The policy only sees the exposed prefix and public tools."""
import json,time
from collections import Counter
from world import World
import chat

ACTION="""Complete the current user request in a stateful simulator. Earlier calls have already run. Use only available functions. ? marks an optional parameter. Use results of previous calls to fill values. Never invent identifiers or required user preferences. Use read-only lookups when they can supply missing facts.
Return ONLY a Python list of the next ready calls using literal keyword arguments. For example [lookup(key='red')]. Wait for observations before dependent actions. Once done, or if the task requires clarification or unavailable functionality, output [] and end this turn. Do not repeat successful actions."""
GATE="""Decide whether to START tool use this turn. Y means an available call is appropriate now, including an appropriate first lookup. N means pause for the user because essential information or functionality is unavailable, or no action is needed. The tools are stateful. Arguments ending in ? are optional."""
def gate(d,h,advice=""):
    return GATE+"\nTools:\n"+d+note(advice)+"\nConversation so far:\n"+h+"\nStart tool use now? Answer with just Y or N."
def note(advice):
    return "\nOptional past experience (only if relevant):\n"+advice[:900] if advice else ""

def actor(d,h,advice):
    return ACTION+"\nAvailable tools:\n"+d+note(advice)+"\nInteraction log:\n"+h+"\nNext list:"
def compact(history):
    return "\n".join(history)[-6900:]

class Session:
    def __init__(self,key,entry):
        self.messages=[];self.key=key;self.env=World(entry);self.history=[];self.calls=[];self.records=[]
        self.issues=Counter();self.retrieval=[]
    def begin(self,t):
        if t>=len(self.env.entry["question"]):return False
        u=self.env.reveal(t)
        self.messages.append(dict(role="user",content=u))
        self.history.append("User: "+u);self.calls.append([])
        self.records.append((self.env.docs(True),compact(self.history),u))
        return True
    def step(self,text):
        calls,ok=chat.parse(text,self.env.spec)
        if not ok:self.issues["parse"]+=1
        if not calls:
            self.messages.append(dict(role="assistant",content=text[:512] if ok else "No action."))
            return False
        if self.calls[-1] and calls==self.calls[-1][-1]:
            self.issues["repeat"]+=1;return False
        self.messages.append(dict(role="assistant",content=text))
        self.calls[-1].append(calls)
        obs=self.env.apply(calls)
        self.messages.extend(dict(role="tool",content=r[:2300]) for r in obs)
        self.history.append("Action: ["+", ".join(calls)+"]")
        self.history.append("Result: "+json.dumps(obs,ensure_ascii=False)[:1700])
        self.issues["error"]+=sum(x.startswith("Error during execution:") for x in obs)
        return True
    def close(self):
        if self.messages[-1]["role"]!="assistant":self.messages.append(dict(role="assistant",content="Please clarify the missing information." if not self.calls[-1] else "Done."))
        if not self.calls[-1]:self.history.append("Assistant: Waiting for clarification or more information.")
    def output(self):
        return dict(key=self.key,calls=self.calls,issues=dict(self.issues),flags=self.flags,
                    turns=len(self.records),proposed=sum(len(v)for v in self.calls),
                    memory=sum(bool(a) for a in self.retrieval))

def run(m,db,keys,policy=None,lookup=None,reflections=None,batch=32,label="run"):
    total=[];clock=time.time()
    for start in range(0,len(keys),batch):
        group=[Session(k,db[k])for k in keys[start:start+batch]]
        for a in group:a.flags=[]
        for t in range(max(len(a.env.entry["question"]) for a in group)):
            active=[a for a in group if a.begin(t)]
            if lookup and hasattr(lookup,"batch"):lookup.batch([a.records[-1][2]for a in active])
            for a in active:
                context=a.records[-1][2]
                memo=lookup(context) if lookup else ""
                if reflections:memo=(memo+"\n"+reflections.get(a.key,"")).strip()
                a.retrieval.append(memo)
            flags=policy(m,[gate(d,h)for a in active for d,h,_ in a.records[-1:]]) if policy else [True]*len(active)
            for a,flag in zip(active,flags,strict=True):a.flags.append(bool(flag))
            work=[a for a in active if a.flags[-1]]
            for step in range(7):
                if not work:break
                prompts=[chat.request(a) for a in work]
                replies=m.generate(prompts,cap=224)
                work=[a for a,r in zip(work,replies,strict=True)if a.step(r)]
            else:
                for a in work:a.issues["limit"]+=1
            for a in active:a.close()
            if t==0 or (t+1)%3==0:
                print(label,start,t+1,len(active),round(time.time()-clock,1),dict(m.stats),flush=True)
        total.extend(group)
    return total

def direct(m,prompts):
    return [x[4]>0 for x in m.features(prompts)]

def dump(folder,name,episodes):
    rows=[e.output() for e in episodes]
    (folder/(name+".json")).write_text(json.dumps(rows))
    print(name,len(rows),sum(r["turns"]for r in rows),sum(r["proposed"]for r in rows),
          sum(sum(r["flags"])for r in rows),sum((Counter(r["issues"])for r in rows),Counter()),flush=True)
