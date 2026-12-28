"""Record ordinary one-action outputs before the simulator observes any of them."""
from pathlib import Path
import os
from common import OUT,stamp,load,save
from actor import Engine
from bank import rebuild,ACTIVE
from template import pick

def seed(j,h,i,attempt):
    assert j in ACTIVE and h in (0,1) and i<128 and attempt in (0,1)
    return 32380000+((j*2+h)*128+i)*2+attempt

def jobs(bank,j,side):
    return [(i,side^((j+i)%2)) for i,row in enumerate(bank) if row['stage']!=j]

def answer(engine,request,bank,j,part):
    rows=[dict(i=i,h=h,cmd=None,tokens=0,attempts=0) for i,h in part]
    for attempt in (0,1):
        todo=[r for r in rows if r['cmd'] is None]
        if not todo:break
        prompts=[bank[r['i']]['case']['prompts'][-1] for r in todo]
        params=[engine.make(temperature=.85,top_p=1.,top_k=-1,max_tokens=640,seed=seed(
            j,r['h'],r['i'],attempt)) for r in todo]
        batch=engine.llm.generate(prompts,params,lora_request=request,use_tqdm=False)
        for r,z in zip(todo,batch,strict=True):
            menu=bank[r['i']]['case']['menus'][-1]
            out=z.outputs[0]
            assert len(z.prompt_token_ids)+640<=20480 and len(out.token_ids)<=640
            r['tokens']+=len(out.token_ids)
            r['attempts']+=1
            cmd,_=pick(out.text,menu)
            assert cmd is None or cmd in menu
            r['cmd']=cmd
    return rows

def main():
    from vllm.lora.request import LoRARequest
    slot=os.environ['SLOT']
    side='57'.index(slot)
    bank,_,counts=rebuild()
    assert all((OUT/f'readout.{j}').exists() for j in ACTIVE)
    assert counts==load(OUT/'fixed')['counts']
    engine=Engine(slot,0)
    for j in ACTIVE:
        cases=jobs(bank,j,side)
        for a in range(4):
            path=OUT/f'point{j}.{a}'
            req=LoRARequest('point'+str(j*4+a),j*4+a+1,str(path.resolve()))
            for offset in range(0,len(cases),8):
                file=OUT/f'{j}.{side}.{a}.{offset}.draw'
                part=cases[offset:offset+8]
                if not file.exists():save(file,answer(engine,req,bank,j,part))
                check=load(file)
                assert [(r['i'],r['h']) for r in check]==part
                stamp('generated',j,a,offset+len(part),len(cases))

if __name__=='__main__':main()
