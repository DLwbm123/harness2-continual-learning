"""Local frozen retrieval and native, free-vocabulary tool generation with a sparse residual."""
import gc,os,subprocess,sys,json
from pathlib import Path
import torch
from torch.nn import functional as F
from slow import History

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
    limit=49152
    cap=256
    def __init__(self):
        sys.executable='python'
        device()
        assert os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING')=='0'
        assert 'Qwen3-Coder-30B-A3B-Instruct-FP8' in Path('weights/README.md').read_text()
        from vllm import LLM,SamplingParams
        self.llm=LLM(model='weights',dtype='bfloat16',max_model_len=self.limit,
                     gpu_memory_utilization=.66,max_num_seqs=16,max_num_batched_tokens=8192,
                     enforce_eager=True,enable_prefix_caching=True,enable_chunked_prefill=True,
                     generation_config='vllm',seed=300,disable_log_stats=True)
        self.tok=self.llm.get_tokenizer()
        self.net=self.llm.llm_engine.model_executor.driver_worker.worker.model_runner.model
        self.dim=self.net.config.hidden_size
        assert self.dim==2048 and self.net.config.num_experts==128
        self.act=SamplingParams(temperature=0,max_tokens=self.cap)
        self.probe=SamplingParams(temperature=0,max_tokens=1,detokenize=False)
        self.generated=self.prefilled=self.queries=self.probes=self.flips=self.peak_length=0
        self.digits={self.tok.encode(str(i),add_special_tokens=False)[0] for i in range(1,10)}
        print('policy loaded',torch.cuda.memory_allocated()//2**20,flush=True)

    def render(self,messages,tools):
        return self.tok.apply_chat_template(messages,tools=tools,tokenize=True,add_generation_prompt=True)

    def parse(self,text,menu):
        if '<function=' not in text:
            return [],text
        from vllm.entrypoints.openai.protocol import ChatCompletionRequest
        from vllm.entrypoints.openai.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser
        if not hasattr(self,'parser'):
            self.parser=Qwen3CoderToolParser(self.tok)
            self.schema=ChatCompletionRequest(model='weights',messages=[dict(role='user',content='task')],
                                              tools=menu)
            self.menu=menu
        assert self.menu==menu
        result=self.parser.extract_tool_calls(text,self.schema)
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

    def call(self,inputs,params):
        assert all(0<len(x)<=self.limit-params.max_tokens for x in inputs)
        self.peak_length=max(self.peak_length,max(map(len,inputs)))
        self.prefilled+=sum(map(len,inputs))
        res=self.llm.generate([dict(prompt_token_ids=x) for x in inputs],params,use_tqdm=False)
        assert len(res)==len(inputs)
        return [r.outputs[0] for r in res]

    def generate(self,inputs,weights):
        count=torch.zeros((),device='cuda',dtype=torch.long)
        def hook(layer,args,z):
            if z is None or not z.numel():return z
            cols,left,right=weights
            h=F.normalize(args[1].float(),dim=1)
            assert len(h)==len(z)
            before=z.argmax(1)
            z.index_add_(1,cols,((h@left)@right).clamp(-2.8,2.8).to(z.dtype))
            count.add_((z.argmax(1)!=before).sum())
            return z
        handle=self.net.logits_processor.register_forward_hook(hook) if weights is not None else None
        try:
            out=self.call(inputs,self.act)
        finally:
            if handle:handle.remove()
        self.flips+=int(count)
        self.queries+=len(out)
        self.generated+=sum(len(r.token_ids) for r in out)
        return out

    def point(self,ids):
        # Unmodified model, last position of the supplied prefix only.
        captured=[]
        def capture(layer,args,z):
            if z is not None and z.numel():
                captured.append((F.normalize(args[1][-1].float(),dim=0).cpu(),z[-1].float().clone()))
        h=self.net.logits_processor.register_forward_hook(capture)
        try:
            self.call([ids],self.probe)
        finally:
            h.remove()
        self.probes+=1
        assert len(captured)==1
        return captured[0]

    def teach(self,order,plain,with_memory,output):
        # Paired preferences at response onset and the operation identifier, with identical prefixes.
        points=[0]
        for i,t in enumerate(output):
            if t in self.digits and self.tok.decode(output[max(0,i-8):i]).endswith('<function=op_'):
                points.append(i)
        rows=[]
        for j in points:
            prefix=list(output[:j])
            x,b=self.point(plain+prefix)
            a=self.point(with_memory+prefix)[1] if plain!=with_memory else b
            first,second=b.topk(2).indices.tolist()
            other=int(a.argmax())
            alt=other if other!=first else second
            delta=a[[first,alt]]-b[[first,alt]]
            shift=float(((delta[0]-delta[1])/2).clamp(-2.8,2.8))
            rows.append((order,x,first,alt,shift))
        return rows

class Consolidator:
    def __init__(self):
        self.log=[]
        self.previous=None
        self.weights=None

    def advance(self,index,rows):
        assert rows and all(row[0]==index for row in rows)
        self.log.extend(rows)
        if index%7:return
        cols=torch.tensor(sorted({t for r in self.log for t in r[2:4]}))
        where={v:i for i,v in enumerate(cols.tolist())}
        prior=torch.zeros(len(rows[0][1]),len(cols),dtype=torch.float64)
        if self.previous is not None:
            prev,mat=self.previous
            prior[:,torch.searchsorted(cols,prev)]=mat
        examples=[]
        for n,x,u,v,val in self.log:
            y=torch.zeros(len(cols))
            y[where[u]],y[where[v]]=val,-val
            examples.append((n,x,y))
        new,fac,info=History(examples,prior,index//7).consolidate()
        self.previous=cols,new
        self.weights=tuple(x.cuda() for x in [cols,*fac])
        info['columns']=len(cols)
        return info
