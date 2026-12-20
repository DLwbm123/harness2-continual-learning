"""Frozen local embeddings, native tool calls and batched, schema-constrained learning callbacks."""
import gc,os,subprocess,sys,json
from pathlib import Path
import torch
from torch.nn import functional as F


def reflection_retry_format(requests):
    """Bound the validated ACE retry to the IDs actually present in the supplied playbooks."""
    import re
    books=[json.loads(task)['playbook'] for _,task in requests]
    valid=[set(re.findall(r'^\[([a-z]+-[0-9]{5})\] helpful=',book,re.M)) for book in books]
    # ACE assigns sequential IDs in the general section. Batch only equal-sized books.
    assert all(ids==valid[0] for ids in valid)
    n=len(valid[0])
    rule=r'\{"id":"('+('|'.join(sorted(valid[0])))+r')","tag":"(helpful|harmful|neutral)"\}'
    tail='' if n<2 else '(,'+rule+'){0,'+str(n-1)+'}'
    tags='('+rule+tail+')?' if n else ''
    return r'\{"reflection":"[ -!#-\[\]-~]{1,320}","tags":\['+tags+r'\]\}'

def device():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='4' and torch.cuda.device_count()==1
    actual=str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
    assigned=subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=uuid',
                    '--format=csv,noheader'],text=True).strip().lower().removeprefix('gpu-')
    assert actual==assigned

class FrozenEncoder:
    encoder_id='Qwen/Qwen3-Embedding-8B'
    revision='1d8ad4ca9b3dd8059ad90a75d4983776a23d44af'
    def __init__(self,root,texts):
        from transformers import AutoModel, AutoTokenizer
        device()
        enc=AutoModel.from_pretrained(root,torch_dtype=torch.bfloat16,local_files_only=True,
                                      attn_implementation='sdpa').eval().to('cuda')
        tok=AutoTokenizer.from_pretrained(root,local_files_only=True,padding_side='left')
        self.table={}
        for text in dict.fromkeys(texts):
            ids=tok(text,return_tensors='pt',truncation=False).to('cuda')
            values=enc(**ids,use_cache=False).last_hidden_state[0,-1].float()
            assert values.numel()==4096 and values.isfinite().all() and float(values.norm())>0
            self.table[text]=F.normalize(values,dim=0).cpu().tolist()
        del enc,values,ids
        gc.collect()
        torch.cuda.empty_cache()
        print('encoded',len(self.table),flush=True)
    def encode(self,texts):
        return [self.table[x] for x in texts]

class Policy:
    limit=32768
    cap=256
    def __init__(self):
        sys.executable='python'
        device()
        assert os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING')=='0'
        assert 'Qwen3-Coder-30B-A3B-Instruct-FP8' in Path('weights/README.md').read_text()
        from vllm import LLM,SamplingParams
        self.llm=LLM(model='weights',dtype='bfloat16',max_model_len=self.limit,
                     gpu_memory_utilization=.58,max_num_seqs=32,max_num_batched_tokens=8192,
                     enforce_eager=True,enable_prefix_caching=True,enable_chunked_prefill=True,
                     generation_config='vllm',seed=300,disable_log_stats=True)
        self.tok=self.llm.get_tokenizer()
        self.act=SamplingParams(temperature=0,max_tokens=self.cap,stop=['</final>'],
                                include_stop_str_in_output=True)
        self.parse_cache={}
        self.meters={}
        print('policy loaded',torch.cuda.memory_allocated()//2**20,flush=True)

    def render(self,messages,tools=None):
        return self.tok.apply_chat_template(messages,tools=tools,tokenize=True,add_generation_prompt=True)

    def parse(self,text,menu):
        if '<function=' not in text:
            return [],text
        from vllm.entrypoints.openai.protocol import ChatCompletionRequest
        from vllm.entrypoints.openai.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser
        key=json.dumps(menu,sort_keys=True)
        if key not in self.parse_cache:
            req=ChatCompletionRequest(model='weights',messages=[dict(role='user',content='task')],tools=menu)
            self.parse_cache[key]=Qwen3CoderToolParser(self.tok),req
        parser,schema=self.parse_cache[key]
        result=parser.extract_tool_calls(text,schema)
        calls=[]
        for t in result.tool_calls:
            try:
                args=json.loads(t.function.arguments or '{}')
            except ValueError:
                return [],text
            if not isinstance(args,dict):
                return [],text
            calls.append(dict(type='function',function=dict(name=t.function.name,arguments=args)))
        return calls,result.content or ''

    def generate(self,inputs,kind='solve',params=None):
        if not inputs:return []
        params=params or self.act
        if any(len(x)>self.limit-params.max_tokens for x in inputs):
            raise RuntimeError('prompt exceeds fixed limit, no truncation')
        res=self.llm.generate([dict(prompt_token_ids=x) for x in inputs],params,use_tqdm=False)
        assert len(res)==len(inputs)
        out=[r.outputs[0] for r in res]
        m=self.meters.setdefault(kind,dict(calls=0,prompt=0,generated=0,peak=0))
        m['calls']+=len(out)
        m['prompt']+=sum(map(len,inputs))
        m['generated']+=sum(len(r.token_ids) for r in out)
        m['peak']=max(m['peak'],max(map(len,inputs)))
        return out

    def structured(self,kind,requests,schema,limit):
        if not requests:return []
        from vllm import SamplingParams
        from vllm.sampling_params import GuidedDecodingParams
        ids=[self.render([{'role':'system','content':system},{'role':'user','content':task}])
             for system,task in requests]
        results=[None]*len(ids)
        for attempt in range(2):
            missing=[i for i,v in enumerate(results) if v is None]
            if not missing:break
            params=SamplingParams(temperature=0,max_tokens=limit*(1+attempt),
                                  guided_decoding=GuidedDecodingParams(json=schema))
            if kind=='reflect' and attempt:
                # The initial schema and every successful first pass are unchanged.
                # One compact retry per failed item, with the original doubled token budget.
                batch=[]
                for i in missing:
                    pattern=reflection_retry_format([requests[i]])
                    retry=SamplingParams(temperature=0,max_tokens=limit*2,
                                         guided_decoding=GuidedDecodingParams(regex=pattern))
                    batch.extend(self.generate([ids[i]],kind,retry))
            else:
                batch=self.generate([ids[i] for i in missing],kind,params)
            for i,r in zip(missing,batch,strict=True):
                try:
                    obj=json.loads(r.text)
                    if isinstance(obj,dict) and all(k in obj for k in schema['required']):
                        results[i]=obj
                except ValueError:
                    pass
                if results[i] is None:
                    print('invalid callback',kind,'pass',attempt+1,'tokens',len(r.token_ids),
                          'reason',r.finish_reason,flush=True)
        if any(v is None for v in results):
            raise RuntimeError('callback did not yield structured output: '+kind)
        return results
