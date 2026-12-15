"""Frozen local retrieval, independent self-judgment, and trajectory comparison."""
import re,json
import torch
import torch.nn.functional as F
import rollout

def encoding(text):
    return "Represent the intent in this user request for retrieving similar procedural experiences.\n"+text[:1400]+"\nIntent:"
def embed(m,texts):
    v=m.features([encoding(t)for t in texts])
    return F.normalize(torch.stack([r[0].float()+r[1].float() for r in v]),dim=1)

class Bank:
    def __init__(self,m,items):
        assert items
        self.model=m;self.items=items;self.index={}
        self.v=embed(m,[q for q,x in items])
        self.center=self.v.mean(0)
        self.key=F.normalize(self.v-self.center,dim=1)
    def batch(self,texts):
        unknown=list(dict.fromkeys(x for x in texts if x not in self.index))
        if unknown:
            q=F.normalize(embed(self.model,unknown)-self.center,dim=1)
            z=(q@self.key.T).argmax(1).tolist()
            self.index.update(zip(unknown,z))
        return [self.index[t]for t in texts]
    def __call__(self,text):
        return self.items[self.batch([text])[0]][1]

def trace(a):
    return "\n".join(s[:405]for s in a.history)[-5350:]

def summarize(m,items):
    prompts=["Review this simulated assistant transcript. You have no grading key. Judge probable success or failure from user requests, observed tool outputs and unmet steps. Distill one concrete reusable strategy for a similar request. Preserve no private names, values, identifiers or exact inputs. Output only Verdict, Title, When applicable, Strategy. Maximum 65 words.\n"+trace(a) for a in items]
    return m.generate(prompts,118)

def key(a):
    return a.records[0][2]

def contrast(m,db,items):
    keys=[a.key for a in items]
    records=[items]
    for j in range(2):
        critique=m.generate(["Inspect this past attempt without an answer key. Find one specific questionable decision, such as a wrong argument, skipped prerequisite, or premature call. Propose an actionable correction for a fresh attempt. Never mention future requests, private values or the final answer. Maximum 55 words.\n"+trace(a)for a in records[-1]],96)
        records.append(rollout.run(m,db,keys,reflections=dict(zip(keys,critique)),label="revision"+str(j+1)))
    prompts=["Three attempts at a simulated task follow. Compare the decision points and actual observations. Identify what worked and what failed. Extract one conditional strategy that is reusable on new requests. Remove all specific values, private names and identifiers. Output only Title, When applicable, Strategy and a pitfall. Maximum 65 words.\n"+
             "\n\n".join("Attempt "+str(j+1)+":\n"+trace(a)[-3350:]for j,a in enumerate(row)) for row in zip(*records)]
    return m.generate(prompts,118),records[1:]

def reviewer(a,i):
    d,h,u=a.records[i]
    seen=sum(1 for x in a.history if x.startswith("User: "))
    assert seen==len(a.records)
    ids=[j for j,s in enumerate(a.history)if s.startswith("User: ")]
    stop=ids[i+1]+1 if i+1<len(ids)else len(a.history)
    outcome="\n".join(a.history[ids[i]+1:stop])[:1800]
    return """Audit whether it was appropriate to initiate a tool call at the marked user turn. Judge readiness from the request, previous turns and public tools. The observed attempt may be wrong. If a later clarification supplied an essential missing fact that no tool could reveal, the earlier turn should wait. A valid lookup counts as a call. Use Y for act, N for wait.
Tools:
"""+d+"\nConversation ending at marked user turn:\n"+h+"\nEvidence recorded after this turn:\n"+outcome+"\nWas a tool call appropriate at the marked turn? Y or N only."

def synthesize(m,items,notes):
    # Construct new imaginary requests from public schemas, never storing old
    # dialogue text in a replay bank. Old self-predictions supply all targets.
    prompts=[]
    for a,note in zip(items,notes):
        docs=a.records[0][0]
        prompts.append("""Write two new realistic standalone requests to test a tool-using assistant. Use these tool signatures. For the first request include all required user-specified information. For the second, omit one essential fact that cannot be looked up. Invent new details and keep the same intent. Output exactly two lines beginning 1. and 2. No explanations.
Tools:\n"""+docs+"\nPrevious strategy:\n"+note)
    out=m.generate(prompts,155)
    result=[]
    for a,v in zip(items,out):
        lines=[re.sub(r"^\s*(?:[12][\.\):\-]\s*|[-*]\s*)","",s).strip() for s in v.splitlines() if s.strip()]
        if len(lines)!=2 or min(map(len,lines))<12 or lines[0]==lines[1]:continue
        for x in lines:result.append(rollout.gate(a.records[0][0],"User: "+x))
    return result

def collect(m,db,groups,refine=True):
    # Each task is acquired as an offline batch from the same frozen behaviour.
    # We never look at another task's transcript while building this task bank.
    out=[]
    for j,keys in enumerate(groups):
        paths=rollout.run(m,db,keys,label="collect"+str(j))
        notes=summarize(m,paths)
        records=[(a,i)for a in paths for i in range(len(a.records))]
        X=[rollout.gate(*a.records[i][:2])for a,i in records]
        weak=[reviewer(a,i)for a,i in records]
        synthetic=synthesize(m,paths,notes)
        m.features(X+weak+synthetic)
        bundle=dict(paths=[a.output() for a in paths],X=X,weak=weak,synthetic=synthetic,
                    current=[a.records[i] for a,i in records],
                    owners=[a.key for a,i in records],notes=list(zip(map(key,paths),notes)))
        if refine:
            cards,trajectories=contrast(m,db,paths)
            bundle.update(refined=list(zip(map(key,paths),cards)),extras=[[a.output() for a in wave]for wave in trajectories])
        out.append(bundle)
        print("captured",j,len(X),len(synthetic),len(notes),dict(m.stats),flush=True)
    return out
