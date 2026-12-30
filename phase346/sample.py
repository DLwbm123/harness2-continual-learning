"""Free generation and a paired recovery of the actual reasoning prefixes.
No terminal label, evaluator, outcome observation, or model-generated adviser enters testing.
"""
from io328 import *
import devices
from engine import Actor,SamplingParams,pick
from roll import make,send,plain
from transitions import ARMS,parse_error,behavior

def restore(e,items):
    ids=read('train.json')
    states=make(e,[dict(id=ids[v['q']],q=v['q'],rep=i) for i,v in enumerate(items)])
    for j in range(max(len(x['prefix']) for x in items)):
        send(e,states,[x['prefix'][j]['act'] if j<len(x['prefix']) else None for x in items])
    for x,s in zip(items,states,strict=True):
        assert x['prefix']==s['steps'] and not s['end'] and x['goal']==s['goal'] and x['menu']==s['menu']
    return states

def stem(e,v):
    if 'Action:' not in v.text:return []
    txt=v.text.rsplit('Action:',1)[0]+'Action:'
    ids=e.tokens(txt)
    if ids!=list(v.token_ids[:len(ids)]):return []
    if e.tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)!=txt:return []
    return ids

def responses(e,net,cases,collect):
    records=[];prompts=[];generated=[];cost=[0,0]
    for j in range(0,len(cases),20):
        pack=cases[j:j+20]
        ss=restore(e,pack)
        tasks=[]
        for v,s in zip(pack,ss,strict=True):
            prompt=plain(e,s)
            p=e.tokens(prompt)
            prompts.append(p)
            for r in range(4):
                seed=(172000000 if collect else 180000000)+v['idx']*1000+10*r
                tasks.append((v,prompt,p,seed))
        picks=[dict(a=None,first=None,second=None) for t in tasks]
        parts=[[] for t in tasks]
        for attempt in range(2):
            ix=[i for i,x in enumerate(picks) if x['a'] is None]
            if not ix:break
            params=[SamplingParams(temperature=.85,max_tokens=640,top_p=1.,top_k=-1,
                                   seed=tasks[i][-1]+attempt) for i in ix]
            outs=e.generate([tasks[i][1] for i in ix],params,net)
            for i,gen in zip(ix,outs,strict=True):
                x,_,p,_=tasks[i]
                assert list(gen.prompt_token_ids)==p
                v=gen.outputs[0];cost[0]+=1;cost[1]+=len(v.token_ids)
                cmd=pick(v.text,x['menu'])[0]
                picks[i]['a']=cmd
                if not cmd:picks[i][('first','second')[attempt]]=parse_error(v.text,x)
                if collect:
                    ids=stem(e,v)
                    if ids:parts[i].append(dict(reason=ids,valid=bool(cmd),source=net))
        for k,x in enumerate(pack):
            records.append(picks[k*4:k*4+4])
            if collect:generated.append([w for group in parts[k*4:k*4+4] for w in group])
        log('replay' if collect else 'prefix',net,len(records),cost)
    return dict(choices=records,cost=cost),prompts,generated

def prepare(e,cases,edges):
    assert not Path('sealed').exists()
    result={};pools={};prompts=None
    for net in ('n4','P'):
        path=out('notes'+net)
        if not path.is_file():
            item,ps,pack=responses(e,net,cases,True)
            save(path,dict(item=item,ps=ps,pack=pack))
        data=read(path)
        if prompts is None:prompts=data['ps']
        assert prompts==data['ps']
        prior=read(Path('../trial345')/out('probe'+net))['actions']
        item=data['item']
        result[net]=dict(cost=item['cost'],**behavior(cases,edges,item['choices'],prior))
        pools[net]=data['pack']
    groups=[]
    for node in range(len(cases)):
        rows=pools['n4'][node]+pools['P'][node]
        groups.append(dict(p=prompts[node],pool=rows))
    prepared=[]
    for row in edges:
        x=dict(row)
        for name in ('a','b'):
            y=e.tokens(' '+row[name])
            assert e.tokens('Action: '+row[name])==e.tokens('Action:')+y and y
            x[name+'_ids']=y
        prepared.append(x)
    ids=sorted({x[k] for x in edges for k in ('left','right')})
    assert len(ids)==86
    n=[len(groups[i]['pool']) for i in ids]
    bad=[sum(not v['valid'] for v in groups[i]['pool']) for i in ids]
    save(out('inputs'),dict(rows=groups,edges=prepared))
    save(out('coverage'),dict(observed=result,ready=min(n)>0,contexts=len(ids),
          reasons=sum(n),invalid=sum(bad),counts=n,missing=n.count(0)))
    log('corpus',len(ids),sum(n),sum(bad),min(n))

def evaluate(e,cases,edges):
    assert read('sealed')['models']==list(ARMS)
    tasks=[(4,q,loc,r) for q,loc in enumerate(read('train.json')) for r in range(8)]
    assert len(tasks)==72
    for model in ARMS:
        path=out('probe'+model)
        if not path.is_file():
            v,_,_=responses(e,model,cases,False)
            save(path,v)
        file=out('test'+model)
        if not file.is_file():
            os.environ['SEEDBLOCK']='181000000'
            data=e.play(tasks,model,'plain')
            assert len(data)==len(tasks) and all((v['q'],v['rep'],v['f'])==(q,r,f)
                   and not v['trigger'] and all(not y['m'] for y in v['rows'])
                   for v,(f,q,_,r) in zip(data,tasks,strict=True))
            save(file,data)
        log('checked',model)

def main():
    cases,edges=read('cases.json'),read('edges.json')
    assert len(cases)==111 and len(edges)==43
    job=read('job.json')
    actor=Actor()
    try:
        if job=='prepare':prepare(actor,cases,edges)
        else:
            assert job=='check'
            evaluate(actor,cases,edges)
    finally:actor.sim.close()

if __name__=='__main__':main()
