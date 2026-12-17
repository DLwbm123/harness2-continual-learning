"""Supplemental, evaluation-only matched first-user-turn replays."""
from pathlib import Path
import os
from device import OUT, HERE, Device, read, write, event
from interactions import Runner


def messages(prev, state, key):
    return read(prev / "record/episodes" / state / (key+".trace"))["result"]["messages"]


def opening(prev, state, key):
    history = messages(prev,state,key)
    assert history[0]["role"] == "assistant" and history[1]["role"] == "user"
    assert not history[0].get("tool_calls") and not history[1].get("tool_calls")
    return (history[0]["content"], history[1]["content"])


class FixedRunner(Runner):
    def generate(self, *, call_name, messages, tools=None, **kwargs):
        from tau2.data_model.message import AssistantMessage
        ctx=self.local
        if call_name=="user_simulator_response" and ctx.calls[call_name]==0:
            key=str((ctx.seed-2931700)//500)
            greeting,request=self.starts[key]
            assert ctx.stage=="play" and not tools and messages[-1].content==greeting
            ctx.calls[call_name]+=1
            return AssistantMessage(role="assistant",content=request,cost=0.)
        return super().generate(call_name=call_name,messages=messages,tools=tools,**kwargs)


def paired_block(prev, key, label, runner, groups):
    parent=read(prev/"output"/("seed-"+key+".json"))
    new=read(prev/"output"/(label+"-"+key+".json"))
    assert [r["id"] for r in parent["rows"]]==[r["id"] for r in new["rows"]]==groups[key]["eval"]
    state=new["state"]
    starts={}
    use={}
    prior={}
    route={}
    for a,b in zip(parent["rows"],new["rows"]):
        i=a["id"]
        greeting, customer=opening(prev,parent["state"],i)
        alt_greeting, alt_customer=opening(prev,state,i)
        assert greeting==alt_greeting
        prior[i] = dict(match=(customer==alt_customer), before=a["calls"].get("agent_response",0)>0,
                        after=b["calls"].get("agent_response",0)>0)
        if state==parent["state"]:
            route[i]="identical"
            use[i]=a
        elif not prior[i]["before"]:
            assert a["turns"]==2 and a["end"]=="user_stop"
            route[i]="early"
            use[i]=a
        elif prior[i]["match"]:
            route[i]="exact"
            use[i]=b
        else:
            route[i]="replay"
            starts[i]=(greeting,customer)
    event("paired_block",label=label,group=key,state=state,replay=len(starts),total=len(use)+len(starts))
    if starts:
        flow=read(prev/"record/episodes"/state/"workflow.spec")
        runner.starts=starts
        fresh=runner.batch(state,flow,list(starts),"paired-"+label+"-"+key)
        for row in fresh:
            i=row["id"]
            assert opening(HERE,state,i)==starts[i] and row["calls"].get("agent_response",0)>0
            use[i]=row
    ordered=[use[i] for i in groups[key]["eval"]]
    write(OUT/(label+"-"+key+".json"),dict(state=state,rows=ordered,route=route,original=prior))
    event("paired_observed",label=label,group=key,n=len(ordered),correct=sum(x["ok"] for x in ordered))


if __name__=="__main__":
    prev=HERE.parent/("trial"+str(int((HERE/"reference").read_text())))
    assert read(prev/"output/done1.json")["complete"]
    groups=read(prev/"output/allocation.json")
    r=FixedRunner(Device(),groups)
    for name in ("vanilla","protected"):
        for group in ("simple","complex"):
            paired_block(prev,group,name,r,groups)
    write(OUT/"done1.json",dict(complete=True))
    event("done",mode="paired")
