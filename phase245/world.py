"""Bounded literal calls to local in-memory simulators, without evaluating model code."""
import ast,copy,importlib,json,random,re
from pathlib import Path
from functools import lru_cache
from bfcl_eval.constants.executable_backend_config import (
    STATELESS_CLASSES, MULTI_TURN_FUNC_DOC_FILE_MAPPING as DOC, CLASS_FILE_PATH_MAPPING as MODULE)
from bfcl_eval.constants import executable_backend_config

VALID={"GorillaFileSystem","TradingBot","VehicleControlAPI","MessageAPI","TravelAPI","TicketAPI","TwitterAPI","MathAPI"}
DIR=Path(executable_backend_config.__file__).resolve().parents[1]/"data/multi_turn_func_doc"
@lru_cache(None)
def catalog(cls):
    assert cls in VALID
    return [json.loads(s) for s in (DIR/DOC[cls]).read_text().splitlines() if s.strip()]

def decode_one(tree):
    assert isinstance(tree,ast.Call) and isinstance(tree.func,ast.Name)
    name=tree.func.id
    assert name.isidentifier() and not name.startswith("_")
    args=[ast.literal_eval(a) for a in tree.args]
    kw={a.arg:ast.literal_eval(a.value) for a in tree.keywords}
    assert None not in kw and len(kw)==len(tree.keywords)
    def ok(x,n=0):
        if n>10:return False
        if x is None or type(x) in (bool,str):return True
        if type(x) in (int,float):return abs(x)<1.e18
        if type(x) in (list,tuple):return all(ok(v,n+1) for v in x)
        if type(x)==dict:return all(ok(v,n+1) and ok(k,n+1) for k,v in x.items())
        return False
    assert ok(args) and ok(kw)
    return name,args,kw

def literal(text):
    if len(text)>12000:raise ValueError("length")
    return decode_one(ast.parse(text.strip(),mode="eval").body)

def plan(text):
    s=text.strip().strip(chr(96)).strip()
    s=re.sub(r"^(python|json)\s+","",s).strip()
    if s in ("[]","DONE","WAIT","ASK",""):return [],True
    if s.startswith("[") and "]" in s:s=s[:s.rfind("]")+1]
    try:
        if len(s)>6000:raise ValueError
        tree=ast.parse(s,mode="eval").body
        parts=tree.elts if isinstance(tree,(ast.Tuple,ast.List)) else [tree]
        assert len(parts)<=8
        for p in parts:decode_one(p)
        return [ast.unparse(p)for p in parts],True
    except (SyntaxError,ValueError,AssertionError,TypeError,RecursionError):
        return [],False

def short(d,brief):
    p=d["parameters"];req=p.get("required",[])
    bits=[]
    for k,v in p.get("properties",{}).items():
        tag=k+("" if k in req else "?")
        if not brief:
            tag+=":"+v.get("type","any")
            if v.get("enum"):tag+="="+str(v["enum"])[:86]
            if "default" in v:tag+="="+str(v["default"])[:36]
        bits.append(tag)
    desc=d.get("description","").split("Tool description:")[-1].strip().split("\n")[0]
    return d["name"]+"("+", ".join(bits)+")"+("" if brief else " "+desc[:152])

class World:
    def __init__(self,entry):
        self.entry=entry
        self.instances={};self.spec={};self.methods={}
        self.hidden={k for s in entry.get("missed_function",{}).values() for k in s}
        state=random.getstate()
        random.seed(350)
        try:
            for c in entry["involved_classes"]:
                assert c in VALID
                cls=getattr(importlib.import_module(MODULE[c]),c);obj=cls()
                if c not in STATELESS_CLASSES:
                    obj._load_scenario(copy.deepcopy(entry["initial_config"].get(c,{})),long_context=False)
                self.instances[c]=obj
                for d in catalog(c):
                    name=d["name"]
                    assert not name.startswith("_")
                    f=getattr(obj,name,None)
                    if callable(f):self.methods[name]=f
                    self.spec[name]=d
            self.rng=random.getstate()
        finally:random.setstate(state)

    def reveal(self,index):
        extra=self.entry.get("missed_function",{}).get(str(index),[])
        self.hidden.difference_update(extra)
        q=self.entry["question"][index]
        msg="\n".join(a["content"] for a in q if a["role"]=="user")
        if extra:msg+=("\nThe following tools are now available: "+", ".join(extra)+". Continue the previous request.")
        assert msg.strip()
        return msg.strip()

    def docs(self,brief=False):
        return "\n".join(short(v,brief)for k,v in self.spec.items() if k not in self.hidden)

    def apply(self,calls):
        out=[];state=random.getstate();random.setstate(self.rng)
        try:
            for text in calls:
                try:
                    k,a,d=literal(text)
                    if k in self.hidden or k not in self.methods:raise ValueError("Tool unavailable")
                    if "precision" in d and int(d["precision"])>1000:raise ValueError("Precision limit")
                    result=self.methods[k](*a,**d)
                    if isinstance(result,dict):
                        try:result=json.dumps(result)
                        except TypeError:result=str(result)
                    out.append(str(result))
                except Exception as error:out.append("Error during execution: "+str(error))
            self.rng=random.getstate()
        finally:random.setstate(state)
        return out
