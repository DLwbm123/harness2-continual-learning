"""Exact causal, last-position features for a single trainable last down projection."""
import os,json,time,sys
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from prepare import tasks,questions,labels,choices
work=Path(__file__).resolve().parent
torch.backends.cuda.matmul.allow_tf32=False
def setup():
    root=work.parent/'trial247'
    assert (root/'ready').is_file()
    base=root/'base'
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,
              torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
    letters=[tok.encode(x,add_special_tokens=False) for x in 'ABCDEF']
    assert all(len(x)==1 for x in letters)
    ids=[x[0] for x in letters]
    c=model.config
    assert c.intermediate_size==9728 and c.hidden_size==2560 and c.num_hidden_layers==36
    head={'w':model.lm_head.weight[ids].detach().cpu(),'g':model.model.norm.weight.detach().cpu(),
          'eps':c.rms_norm_eps,'ids':ids}
    return tok,model,head
def prompts(tok,d,i):
    option='\n'.join(f'{chr(65+j)}. {k}' for j,k in enumerate(choices(i)))
    topics=labels[i] if i==5 else [None]
    left='@@@ARTICLE@@@'
    pairs=[]
    for topic in topics:
        tail='\nIs the article about '+topic+'?' if topic else ''
        chat=tok.apply_chat_template([{'role':'user','content':questions[i]+'\n\n'+left+'\n'+tail+
                        '\nChoices:\n'+option+'\nReturn only the single correct letter.'}],tokenize=False,add_generation_prompt=True)
        a,b=chat.split(left)
        pairs.append(tuple(tok.encode(x,add_special_tokens=False) for x in (a,b)))
    limit=1024-max(len(a)+len(b) for a,b in pairs)
    result=[];lost=0
    for t in d['texts']:
        x=tok.encode(t,add_special_tokens=False)
        if len(x)>limit:
            lost+=1
            x=x[:limit]
        for a,b in pairs:result.append(a+x+b)
    return result,lost
def blocks(data):
    buf=[]
    for j in sorted(range(len(data)),key=lambda j:len(data[j])):
        if len(buf)>=112 or ((len(buf)+1)*len(data[j])>12288 and buf):
            yield buf
            buf=[]
        buf.append(j)
    if buf:yield buf
@torch.no_grad()
def representation(model,tok,features,batch):
    lengths=torch.tensor([len(features[j]) for j in batch])
    tokens=torch.nn.utils.rnn.pad_sequence([torch.tensor(features[j]) for j in batch],batch_first=True,
                                            padding_value=tok.pad_token_id).cuda()
    idx=torch.arange(len(batch),device='cuda'),(lengths-1).cuda()
    out={}
    def collect(name):
        def pre(module,args):
            out[name]=args[0][idx].clone()
        return pre
    handles=[r.register_forward_pre_hook(collect(k)) for r,k in (
        (model.model.layers[-1].mlp.down_proj,'x'),(model.model.norm,'h'))]
    try:
        # Right padding comes after every retained position and is causally invisible.
        y=model.model(input_ids=tokens,use_cache=False,return_dict=True).last_hidden_state[idx]
    finally:
        for r in handles:r.remove()
    test=model.model.norm(out['h'])
    assert torch.equal(y,test) and torch.isfinite(out['x']).all() and torch.isfinite(y).all()
    return out['x'].cpu(),out['h'].cpu()
@torch.no_grad()
def extract(splits,output,src=None):
    t=time.time()
    tok,model,head=setup()
    print('loaded',round(time.time()-t,2),'ids',head['ids'],flush=True)
    output.mkdir(exist_ok=True)
    torch.save(head,output/'head.pt')
    report=[]
    for split in splits:
        data=json.loads(((src or work)/(split+'.json')).read_text())
        assert len(data)==10
        for i,d in enumerate(data):
            assert ('y' in d)==(split!='test')
            doc=output/f'{split}{i}.pt'
            if doc.is_file():
                print('reuse',split,i)
                continue
            features,lost=prompts(tok,d,i)
            x=torch.empty((len(features),9728),dtype=torch.bfloat16)
            h=torch.empty((len(features),2560),dtype=torch.bfloat16)
            seen=set()
            elapsed=time.time()
            for bi,batch in enumerate(blocks(features)):
                x[batch],h[batch]=representation(model,tok,features,batch)
                seen.update(batch)
                if bi%48==47:print('batch',split,i,bi+1,len(seen),round(time.time()-t,1),flush=True)
            assert len(seen)==len(features)
            pack={'x':x,'h':h,'k':len(choices(i)),'n':len(d['texts']),'j':len(labels[i]) if i==5 else 1}
            if 'y' in d:
                pack['y']=torch.tensor(d['y'],dtype=torch.int64)
                pack['probe']=features[0]
            tmp=doc.with_suffix('.part')
            torch.save(pack,tmp)
            tmp.replace(doc)
            info={'split':split,'task':i,'n':pack['n'],'rows':len(x),'truncated':lost,'tokens':sum(map(len,features)),
                  'secs':round(time.time()-elapsed,2),'elapsed':round(time.time()-t,2),
                  'peak_MiB':int(torch.cuda.max_memory_allocated()/2**20)}
            report.append(info)
            print(info,flush=True)
    return report
if __name__=='__main__':
    cfg=json.loads((work/'setup.json').read_text())
    r=extract(cfg['splits'],work/'table')
    (work/'complete.json').write_text(json.dumps(r))
