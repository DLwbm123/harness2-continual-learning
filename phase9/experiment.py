"""Frozen interface calibration with counterbalanced semantics and codebooks."""
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/("phase3" if (HERE.parent/"phase3").is_dir() else "trial03")))
import run as base

ACTIONS=[
 (["sum","settled","any"],"Net the signed amounts on settled records.","Sum settled postings including both debits and credits."),
 (["sum","pending","any"],"Net the signed amounts on pending records.","Sum pending postings including both debits and credits."),
 (["count","settled","any"],"Count the settled records.","How many records have settled status?"),
 (["count","pending","any"],"Count the pending records.","How many records have pending status?"),
 (["max","settled","any"],"Give the largest single settled amount.","Which amount is highest among the settled postings?"),
 (["max","pending","any"],"Give the largest single pending amount.","Which amount is highest among the pending postings?"),
 (["mean","settled","any"],"Give the average amount per settled record.","Calculate the arithmetic mean of settled postings."),
 (["mean","pending","any"],"Give the average amount per pending record.","Calculate the arithmetic mean of pending postings."),
 (["sum","*","positive"],"Add positive amounts across all statuses.","Omit debits and sum the incoming amounts from every status."),
 (["abs_sum","*","negative"],"Sum the magnitudes of negative amounts across all statuses.","Omit credits and give the absolute total of all debits.")
]
WORDS=["larger","unchanged","smaller"]

def stimulus(kind,i,version):
    if kind=="action":
        target=i%10
        order=[(j-version*5)%10 for j in range(10)]
        labels=list("ABCDEFGHIJ")
        values=[ACTIONS[n][0] for n in order]
        msg=dict(request=ACTIONS[target][1+i//10], options=dict(zip(labels,values)))
        return msg,labels,values,ACTIONS[target][0]
    operation="sum" if (i//3)%2==0 else "count"
    rng=random.Random(130+i)
    before=[dict(status=s,amount=rng.randint(3,90)) for s in ("settled","pending","settled")]
    after=[r.copy() for r in before]
    expected=WORDS[i%3]
    if expected=="larger":
        after.append(dict(status="settled",amount=11))
    elif expected=="smaller":
        after.pop(0)
    else:
        after[1]["amount"]+=7
    labels=list("USD")
    values=[WORDS[(j+version)%3] for j in range(3)]
    msg=dict(request=("Sum the amounts on settled rows." if operation=="sum" else "Count the settled rows."),
             before=before,after=after,option_meanings=dict(zip(labels,values)))
    return msg,labels,values,expected

def call(prompt,labels,short):
    payload=dict(model="worker",temperature=0,seed=821,max_tokens=2 if short else 128,
                 messages=[dict(role="user",content=prompt)])
    if short:payload["guided_choice"]=labels
    req=urllib.request.Request("http://127.0.0.1:18741/v1/chat/completions",data=json.dumps(payload).encode(),
                               headers={"Content-Type":"application/json"})
    for attempt in range(3):
        try:
            with base.OPENER.open(req,timeout=100) as res: return json.load(res)
        except OSError:
            if attempt==2:raise
            time.sleep(2)

def main():
    for kind,n in (("action",20),("direction",30)):
        for i in range(n):
            for version in (0,1):
                msg,labels,values,expected=stimulus(kind,i,version)
                for short in (True,False):
                    interface="symbol" if short else "content"
                    path=base.ROOT/kind/f"{i}-{version}-{interface}.json"
                    if path.exists():continue
                    task=("Select the action that implements the request. An action is [reduction,status,sign]. "
                          "* means all statuses. abs_sum adds magnitudes." if kind=="action" else
                          "Compare the requested numerical answer before and after the change.")
                    if short: form="Return only its option symbol."
                    elif kind=="action": form='Return a JSON object with only "answer" containing the selected three-element action array.'
                    else: form='Return a JSON object with only "answer" containing one of "larger", "unchanged", "smaller".'
                    result=call(task+" "+form+"\n"+json.dumps(msg),labels,short)
                    reply=result["choices"][0]["message"]["content"].strip()
                    if short:
                        answer=values[labels.index(reply)] if reply in labels else None
                    else:
                        try:
                            obj=json.loads(re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$","",reply))
                            answer=obj.get("answer") if isinstance(obj,dict) else None
                        except ValueError:answer=None
                    base.save(path,dict(kind=kind,case=i,version=version,interface=interface,reply=reply,
                                        answer=answer,expected=expected,valid=answer in values,correct=answer==expected,usage=result["usage"]))
            print(kind,i,flush=True)
    base.save(base.ROOT/"complete.json",dict(cases=50,requests=200))

if __name__=="__main__": main()
