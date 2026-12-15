"""Native tool turns using only Qwen's locally shipped chat template."""
import json,re,ast
from world import plan
SYSTEM="""You are a helpful assistant working with stateful tools. Accomplish exactly the user's request, including all requested steps. Use the provided tools and their observations. Resolve available information by lookup if appropriate. Do not guess identifiers or missing user preferences. Ask for clarification if critical parameters cannot be inferred. If a necessary tool is missing, say so. Do not add extra actions. Avoid repeating successful calls. Once the request is complete give a very short final response."""
def request(session):
    tools=[]
    for name,d in session.env.spec.items():
        if name in session.env.hidden:continue
        tools.append(dict(name=name,description=d["description"].split("Tool description:")[-1].strip()[:265],
                          parameters=d["parameters"]))
    ctx=session.retrieval[-1]
    sys=SYSTEM+("\nExperience from other cases (may not apply): "+ctx[:980] if ctx else "")
    return (json.dumps([dict(role="system",content=sys)]+session.messages,ensure_ascii=False),
            json.dumps(tools,ensure_ascii=False))

def encode(tok,key):
    msg,tools=map(json.loads,key)
    def make():
        return tok.apply_chat_template(msg,tools=tools,tokenize=True,add_generation_prompt=True)
    row=make()
    if len(row)>13700:
        # Keep all signatures and the most recent turns. Avoid splitting XML syntax.
        for d in tools:
            for p in d["parameters"].get("properties",{}).values():
                if "description" in p:p["description"]=p["description"][:56]
        row=make()
        while len(row)>13700 and len(msg)>2:
            nextuser=next((j for j in range(2,len(msg))if msg[j]["role"]=="user"),None)
            if nextuser is None:break
            del msg[1:nextuser]
            row=make()
    return row

def convert(v,typ):
    text=v.strip()
    if typ=="string":
        if len(text)>1 and text[:1]==text[-1:] and text[0] in ('"',"'"):
            try:
                z=ast.literal_eval(text)
                if isinstance(z,str):return z
            except (ValueError,SyntaxError):pass
        return text
    if typ=="integer":
        try:return int(text)
        except ValueError:return text
    if typ=="float":
        try:return float(text)
        except ValueError:return text
    if typ=="boolean" and text.lower()in("true","false"):return text.lower()=="true"
    try:return json.loads(text)
    except ValueError:
        try:return ast.literal_eval(text)
        except (ValueError,SyntaxError):return text

def parse(s,spec):
    groups=re.findall(r"<function=([A-Za-z_]\w*)>\s*(.*?)</function>",s,re.S)
    if not groups:
        if s.lstrip().startswith("["):return plan(s)
        return [],("<tool_call>" not in s and "<function=" not in s)
    calls=[]
    for name,params in groups:
        kv=re.findall(r"<parameter=([A-Za-z_]\w*)>(.*?)</parameter>",params,re.S)
        if len(kv)!=params.count("<parameter="):return [],False
        props=spec.get(name,{}).get("parameters",{}).get("properties",{})
        values=[k+"="+repr(convert(v,props.get(k,{}).get("type","string")))for k,v in kv]
        calls.append(name+"("+", ".join(values)+")")
    return plan("["+", ".join(calls)+"]")
