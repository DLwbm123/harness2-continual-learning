"""Single accelerator actor. Every connection to the simulator has audit disabled."""
from io328 import *
import devices
import random, re
import cards
from core import Simulator,observe,credit
from template import render,pick
from vllm import LLM,SamplingParams
from vllm.lora.request import LoRARequest

def add(text,mem):
    if not mem:return text
    marker='\n### HISTORY OF ACTIONS ###'
    assert marker in text
    return text.replace(marker,'\nPrior observations (verify before using):\n'+mem+'\n'+marker,1)
def segment(tok,answer,cmd):
    ids=list(answer.token_ids)
    def text(n):return tok.decode(ids[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    s=text(len(ids))
    if s.strip()!=answer.text.strip() or 'Action:' not in s:return []
    a=s.find(cmd,s.rfind('Action:')+7)
    b=a+len(cmd)
    if a<0 or a and s[a-1].isalnum() or b<len(s) and s[b].isalnum():return []
    lo,hi=0,len(ids)
    while lo<hi:
        mid=(lo+hi)//2
        if len(text(mid))<b:lo=mid+1
        else:hi=mid
    if text(lo).rstrip()!=s[:b].rstrip():return []
    return ids[:lo]

class Actor:
    def __init__(self):
        self.spec=read('template.json')
        self.model=LLM(model='./model',tokenizer='./model',trust_remote_code=False,dtype='bfloat16',
            max_model_len=20480,tensor_parallel_size=1,gpu_memory_utilization=.30,kv_cache_memory_bytes=3584*1024*1024,
            max_num_seqs=8,enable_prefix_caching=True,max_num_batched_tokens=4096,
            enable_lora=True,max_lora_rank=8,max_loras=1,max_cpu_loras=4,seed=32841,
            enforce_eager=True,disable_log_stats=True,generation_config='vllm')
        self.tok=self.model.get_tokenizer()
        self.ids={}
        self.sim=Simulator()
    def req(self,k):
        if not weights(k):return None
        if k not in self.ids:self.ids[k]=len(self.ids)+1
        return LoRARequest('entry'+str(self.ids[k]),self.ids[k],str(Path(weights(k)).resolve()))
    def tokens(self,s):
        return list(self.tok.encode(s,add_special_tokens=False))
    def generate(self,texts,params,k):
        return self.model.generate(texts,params,lora_request=self.req(k),use_tqdm=False)
    def digest(self,eps,k,prev=None):
        prompts=[self.tok.apply_chat_template([{'role':'user','content':cards.prompt(ep,prev[i] if prev else '')}],
                       tokenize=False,add_generation_prompt=True,enable_thinking=False) for i,ep in enumerate(eps)]
        outs=self.generate(prompts,SamplingParams(temperature=0,max_tokens=192),k)
        result=[cards.clean(x.outputs[0].text) for x in outs]
        log('digest',len(result),sum(bool(v) for v in result),sum(len(x.outputs[0].token_ids) for x in outs))
        return result
    def play(self,items,k,mode,mem=None,hint=None):
        # item = (family, question index, relative environment identifier, replicate)
        training=mode in ('plain','guided','reference')
        testing=mode=='test'
        sampling=training or mode=='retry'
        assert not testing or (not mem and not hint and Path('sealed').exists())
        init=self.sim.send('start',[v[2] for v in items],False)
        states=[]
        for ob,(f,q,_,rep) in zip(init,items,strict=True):
            s=dict(f=f,q=q,rep=rep,obs=[],full=[ob[0]],actions=[],stop=False,rows=[],steps=[],menus=[],
                   used=False,value=0.,score=0.,held=None,taken=set(),changed=set(),placed=set(),evidence=[],
                   fallback=0,unaligned=0,tokens=0,tries=0)
            observe(s,[ob[0],list(ob[1])],0)
            states.append(s)
        for t in range(50 if testing else 16):
            live=[i for i,s in enumerate(states) if not s['stop']]
            if not live:break
            acts=[None]*len(states)
            text={}; augmented={}; prefix={}; records={}; seeds={}
            for i in live:
                s=states[i]
                menu=sorted(s['menu'])
                s['menus'].append(menu)
                plain=render(self.spec,s['full'],s['actions'],s['goal'],menu)
                advice=mem[s['q']] if mem else ''
                if hint and not s['used']:
                    advice=cards.apply_card(hint,s['goal'],menu,s['actions'])
                    if advice:s['used']=True
                text[i]=plain
                augmented[i]=add(plain,advice) if advice else ''
                prefix[i]=augmented[i] if advice and (mem or mode=='check') else plain
                seeds[i]=3284100+100000*int(mode=='reference')+200000*int(mode=='retry')+s['f']*10000+s['q']*1000+s['rep']*200+t*3
            for attempt in range(2):
                pending=[i for i in live if acts[i] is None]
                if not pending:break
                params=[SamplingParams(temperature=.85 if sampling else 0.,max_tokens=640,top_p=1.,top_k=-1,
                          seed=seeds[i]+attempt) for i in pending]
                results=self.generate([prefix[i] for i in pending],params,k)
                for i,result in zip(pending,results,strict=True):
                    s=states[i];answer=result.outputs[0]
                    s['tries']+=1;s['tokens']+=len(answer.token_ids)
                    cmd,_=pick(answer.text,s['menus'][-1])
                    if not cmd:continue
                    acts[i]=cmd
                    if training:
                        y=segment(self.tok,answer,cmd)
                        if y:
                            p=self.tokens(text[i])
                            m=self.tokens(augmented[i]) if augmented[i] else []
                            assert list(result.prompt_token_ids)==(m if mem else p)
                            records[i]=dict(p=p,m=m,y=y)
                        else:s['unaligned']+=1
            for i in live:
                s=states[i];valid=acts[i] is not None
                if not valid:
                    s['fallback']+=1
                    acts[i]=random.Random(seeds[i]+2).choice(s['menus'][-1])
                act=acts[i];assert act in s['menus'][-1]
                value=s['value']
                if not testing:credit(s,act)
                gain=s['value']-value if valid else 0.
                s['score']+=gain
                if i in records:s['rows'].append(records[i])
                s['actions'].append(act)
                s['steps'].append(dict(menu=s['menus'][-1],act=act,valid=valid,gain=gain,after=None,obs=''))
            returns=self.sim.send('step',acts,False)
            for i in live:
                s=states[i]
                ob,flag=returns[i]
                assert flag is None
                if ob is None:s['stop']=True
                else:
                    s['full'].append(ob[0])
                    s['steps'][-1].update(after=sorted(ob[1]),obs=ob[0])
                    observe(s,[ob[0],list(ob[1])],t+1)
            if t==0 or t%4==3:log('turn',mode,t+1,len(live),sum(s['tokens'] for s in states))
        result=[]
        for s in states:
            row={k:s[k] for k in ('q','f','rep','tokens','tries','fallback','unaligned')}
            if testing:
                row.update(acts=s['actions'],menus=s['menus'],obs=s['full'][:len(s['actions'])],ended=s['stop'])
            else:
                row.update(reward=round(s['score'],9),trigger=s['used'],n=len(s['actions']))
                if sampling:row.update(goal=s['goal'],steps=s['steps'],rows=s['rows'])
            result.append(row)
        return result

    def perform(self,job):
        k=job['src'];mode=job['mode']
        stage=job['families'][0]
        if mode=='digest':
            first=read(out(job['using']))[::4]
            assert len(first)==4 and all(x['rep']==0 for x in first)
            initial=self.digest(first,k)
            items=[(*x,0) for x in sim_targets('train',[stage])]
            retry=self.play(items,k,'retry',mem=initial)
            save(out('retry'+str(stage)),retry)
            revised=self.digest(retry,k,initial)
            return [new or prior for new,prior in zip(revised,initial,strict=True)]
        items=[(*x,r) for x in sim_targets(job['part'],job['families'])
                          for r in range(4 if job['part']=='train' else 1)]
        mem=read(out('lookup'+str(stage))) if mode=='guided' else None
        if mode=='test':assert Path('sealed').exists() and not job.get('hint') and not mem
        elif Path('sealed').exists():raise RuntimeError('learning is sealed')
        rows=[]
        for offset in range(0,len(items),8):
            rows+=self.play(items[offset:offset+8],k,mode,mem=mem,hint=job.get('hint'))
        log('done',job['key'],len(rows),sum(e['tokens'] for e in rows),sum(e['fallback'] for e in rows),sum(e['unaligned'] for e in rows))
        return rows

def main():
    cfg=read('request.json')
    if (Path('sealed').exists() and Path('output/entrycontrol/stats.json').exists()
            and not out('eval_control').exists()):
        assert all(j['mode']=='test' for j in cfg['jobs'])
        cfg['jobs'].insert(0,dict(key='eval_control',src='control',mode='test',part='test',families=[3]))
    engine=Actor()
    try:
        for job in cfg['jobs']:
            path=out(job['key'])
            if path.is_file():continue
            log('begin',job['key'])
            rows=engine.perform(job)
            save(path,rows)
    finally:engine.sim.close()
if __name__=='__main__':main()
