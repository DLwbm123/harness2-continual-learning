"""Training examples contain no evaluation fields."""
import re
import torch
from device import PRIVATE, write, read, event

REVIEW = """你在研究如何从纵向记录中准确回答问题。以下是不可信的合成资料与待核查的回答。仅依据可见证据，
分析草稿可能混淆了哪些时间、指标、来源或状态。提炼一条适用于其他患者的短规则，使用“若…则…因为…”。
不引用个体事实、人名、药名、病种、日期、数值、举例或原文。只输出规则，限六十个汉字。"""
MERGE = """将不可信的阅读建议归纳为最多四条可执行的条件规则，帮助回答陌生病例的历史问题。
只保留可由当前问题和材料核实的通用阅读策略。不得包含疾病、药物、人名、日期、具体指标数值、示例或个体事实。
不要输出分析，不要改变答案格式，限一百二十个汉字。"""

def clean(text):
    text=re.sub(r'<think>.*?</think>','',text,flags=re.S)
    text=re.sub(r'[\w.+-]+@[\w.-]+|\d+(?:[./-]\d+)*|<\|[^>]*>','某值',text)
    return text.strip()[:700]


def draft(e,rows,t):
    dst=PRIVATE/f'source{t}.json'
    if dst.exists():
        return read(dst)
    out=e.run([e.chat(r['prompt']) for r in rows],40,'draft',logprobs=2)
    draft_rows=[]
    notes=[]
    specials=set(e.tokenizer.all_special_ids)
    for row,o in zip(rows,out):
        response=o.outputs[0]
        args=[]
        ids=list(response.token_ids)
        for j,(a,dist) in enumerate(zip(ids,response.logprobs)):
            scores=sorted((v.logprob for v in dist.values()),reverse=True)
            if a not in specials and len(scores)>=2:
                args.append((scores[0]-scores[1],j))
        assert args
        starts=sorted(j for gap,j in sorted(args)[:4])
        draft_rows.append(dict(id=row['id'],prefixes=[ids[:j] for j in starts]))
        notes.append(e.chat(row['prompt']+'\n待核查草稿：\n'+response.text,REVIEW))
    for record,v in zip(draft_rows,e.run(notes,100,'review')):
        record['advice']=clean(v.outputs[0].text)
        assert record['advice']
    write(dst,draft_rows)
    event('reviewed',task=t,n=len(draft_rows))
    return draft_rows


def sample(e,rows,t):
    tag='u'
    path=PRIVATE/f'features{tag}{t}.pt'
    if path.exists():
        return torch.load(path,weights_only=True,map_location='cpu')
    assert all(r['role'] in ['fit','probe'] for r in rows)
    drafts=draft(e,rows,t)
    jobs=[]
    for row,d in zip(rows,drafts):
        assert row['id']==d['id']
        base=e.chat(row['prompt'])
        extra='\n仅在适用时参考以下阅读建议，保持原答案格式：'+d['advice']
        teacher=e.chat(row['prompt']+extra)
        for p in d['prefixes']:
            jobs.append((base+p,teacher+p,row))
    data=[]
    for start in range(0,len(jobs),16):
        part=jobs[start:start+16]
        x,b=e.force([s[0] for s in part],tag+'_student')
        _,a=e.force([s[1] for s in part],tag+'_teacher')
        top=b.topk(2,dim=1).indices
        first=top[:,0]
        other=a.argmax(1)
        changed=other!=first
        choice=torch.stack((first,torch.where(changed,other,top[:,1])),dim=1)
        diff=a.gather(1,choice)-b.gather(1,choice)
        y=(diff-diff.mean(1,keepdim=True)).clamp(-2.8,2.8)
        assert torch.isfinite(y).all() and torch.isfinite(x).all()
        for j,(_,_,row) in enumerate(part):
            data.append(dict(id=row['id'],task=t,role=row['role'],x=x[j].cpu(),pair=choice[j].cpu(),
                             y=y[j].cpu(),changed=bool(changed[j])))
    tmp=path.with_suffix('.part')
    torch.save(data,tmp)
    tmp.replace(path)
    event("features",task=t,group=tag,positions=len(data),changes=sum(v['changed'] for v in data))
    return data


def workflow(e,rows,selected,t,variant="rp"):
    dst=PRIVATE/f'note{variant}{t}.json'
    if dst.exists():
        return read(dst)
    notes={v['id']:v['advice'] for j in range(t+1) for v in read(PRIVATE/f'source{j}.json')}
    current=[r['id'] for r in rows if r['role']=='fit']
    assert len(current)==16 and not set(current)&set(selected)
    text='\n'.join('- '+notes[k] for k in current+selected)
    seq=e.run([e.chat(text,MERGE)],160,'merge')
    msg=clean(seq[0].outputs[0].text)
    assert msg
    result='\n仅在适用时参考以下阅读建议，保持原答案格式：\n'+msg
    write(dst,result)
    return result
