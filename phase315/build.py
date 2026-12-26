"""Build from a materialized 314 runtime. Assert each edit applies exactly once."""
from pathlib import Path
import sys

def changed(code,*pairs):
    for before,after in pairs:
        assert code.count(before)==1,before
        code=code.replace(before,after)
    return code

def build(source,dest):
    source,dest=Path(source),Path(dest)
    def read(name):return (source/(name+'.py')).read_text()
    def put(name,code):
        path=dest/(name+'.py')
        compile(code,str(path),'exec')
        if path.exists():assert path.read_text()==code
        else:
            with path.open('x') as f:f.write(code)
    for name in ['agent','core','cohort','world','template']:
        put(name,read(name))
    put('admit',changed(read('admit'),
        ('import os','import os\nfrom devices import physical,MIN_MIB'),
        ("d=os.environ['SLOT']","d=physical(os.environ['SLOT'])"),
        ("assert d in ('5','7') and ","assert "),
        ('min_mib=56500','min_mib=MIN_MIB')))
    put('common',changed(read('common'),
        ('BUDGET=42000','from devices import physical,MIN_MIB\nBUDGET=MIN_MIB'),
        ("['CUDA_VISIBLE_DEVICES']==device","['CUDA_VISIBLE_DEVICES']==physical(device)"),
        ("ORDERS={'5':(0,1),'7':(1,0)}","ORDERS={'5':tuple(range(6)),'7':tuple(range(6))}"),
        ('stage in (0,1)','stage in range(6)'),
        ('family in (0,1)','family in range(6)'),
        ('3140000+','3150000+')))
    def limited(code):
        return changed(code,
            ('gpu_memory_utilization=.40','gpu_memory_utilization=.30,kv_cache_memory_bytes=3584*1024*1024'),
            ('max_num_batched_tokens=8192','max_num_batched_tokens=4096'))
    put('sample',changed(limited(read('sample')),
        ('from core import','from weighting import capture,diagnostics\nfrom core import'),
        ('logprobs=0','logprobs=8'),
        ('span(self.tok,x.prompt_token_ids,response,cmd)','capture(self.tok,x.prompt_token_ids,response,cmd,menus[i])'),
        ("high_command_prob=sum(sum(r['raw'])","high_command_prob=sum(sum(r['raw'][r['first']:])"),
        ("and sum(r['raw'])>=","and sum(r['raw'][r['first']:])>="),
        ("command_tokens=sum(len(r['raw'])","command_tokens=sum(len(r['raw'])-r['first']"),
        ('return rows,stats,shadow','stats.update(diagnostics(rows))\n    return rows,stats,shadow')))
    put('update',changed(read('update'),
        ('import math','import math\nfrom weighting import weights'),
        ('len(batch)>=4 or (len(batch)+1)*n>3072',
         "len(batch)>=4 or (len(batch)+1)*n>3072 or sum(len(b['raw']) for b in batch)+len(r['raw'])>480"),
        ('set_per_process_memory_fraction(.40','set_per_process_memory_fraction(.30'),
        ("weights=torch.tensor([r['adv'] for r in batch for _ in r['raw']],device=target.device)",
         """focused=config()[0]=='7'
        coef=torch.tensor([r['adv']*x for r in batch for x in weights(r,focused)],device=target.device)"""),
        ('-(weights*','-(coef*'),('and weights.any()', 'and coef.any()'),
        ("use=[r for r in rows if r['t']==0]","use=[r for r in rows if r['t']==0][:2]"),
        ("log=load(OUT/(key+'.sample'))","src=key if stage else tag('5',0)\n    log=load(OUT/(src+'.sample'))"),
        ("rows=load(OUT/(key+'.rows'))","rows=load(OUT/(src+'.rows'))")))
    # The only inference change between the two repeated seeds is the random fallback stream.
    put('measure',changed(read('measure'),('3129800+index',"int(os.environ['STREAM'])+index")))
    put('generator',changed(limited(read('generator')),
        ("policy(os.environ['SLOT'],2)","policy(os.environ['SLOT'],int(os.environ['AT']))"),
        ("'warm'+os.environ['SLOT']+'.json'","'warm'+os.environ['LABEL']+'.json'")))
    put('launcher',changed(read('run').split('def enroll(slot):',1)[0],
        ('from common import','from devices import physical\nfrom common import'),
        ("['CUDA_VISIBLE_DEVICES']==slot","['CUDA_VISIBLE_DEVICES']==physical(slot)"),
        ("'nvidia-smi','-i',slot","'nvidia-smi','-i',physical(slot)")))
    put('guard',changed(read('guard'),
        ('deadline-start==21600','deadline-start==64800'),
        ('from contextlib import','from devices import physical,MIN_MIB\nfrom contextlib import'),
        ("'nvidia-smi','-i',device","'nvidia-smi','-i',physical(device)"),
        ("'CUDA_VISIBLE_DEVICES':device","'CUDA_VISIBLE_DEVICES':physical(device)"),
        ('assert free>=53000','assert free>=MIN_MIB')))

if __name__=='__main__':build(*sys.argv[1:])
