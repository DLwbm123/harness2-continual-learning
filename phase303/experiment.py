"""Four conditions, nine independent families, full acquisition streams, no evaluation feedback."""
from pathlib import Path
import gzip,json,os,time
import torch
from evobench.runner import Dataset,stable_order,checkpoint_values
from evobench.session import EpisodeSession,visible_task,visible_tools
from evobench.execution.trajectory import replay_trajectory
from evobench.evaluation.report import build_evaluation_report
from cohort import SEEDS,ARMS
from actor import opening,interact,Turn
from model import Policy,FrozenEncoder
from methods import Arm,teach

H=Path(__file__).resolve().parent
OUT=H/'output'
REC=H/'record'
SNAP=dict(inspection_status='uninspectable',claims=[])

def write(f,data):
    b=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    tmp=f.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(b,compresslevel=1) if f.suffix=='.gz' else b)
    tmp.replace(f)

def read(f):
    b=f.read_bytes()
    return json.loads(gzip.decompress(b) if f.suffix=='.gz' else b)

def log(**values):
    print(json.dumps(dict(utc=int(time.time()),**values)),flush=True)

class Family:
    def __init__(self,ds,row,seed,enc):
        self.key=row['family']
        self.train,self.tests=[stable_order(ds.instances(self.key,k),self.key,seed)
                              for k in ['acquisition','test']]
        self.units=[Arm(a,enc) for a in ARMS]
        self.tools=ds.tools(self.key)
        self.public=visible_tools(self.tools)
        self.by_id={x['instance_id']:j for j,x in enumerate(stable_order(self.tests,self.key,0))}
        self.level=row['level']
        self.counts=dict(checkpoint_values(len(self.train),'five'))
        assert len(self.tests)==5 and len(self.train)==row['train'] and len(self.tools)==row['tool_count']

class Trial:
    def __init__(self,f,arm,snapshot,x,pct,tag):
        self.x,self.f,self.a,self.tag=x,f,arm,tag
        self.env=EpisodeSession(x,f.tools,pct)
        user=opening(visible_task(x))
        self.turn=Turn(user,f.public,self.env.call_tool,arm.context(snapshot,user))

    def evidence(self):
        return self.a,self.x['instance_id'],self.turn.observation()

    def score(self):
        t=self.turn
        assert t.reason and t.ncalls==len(self.env.events)
        tr=self.env.trajectory(declared_complete=t.reason=='answer',artifact_snapshot=SNAP)
        score=replay_trajectory(instance=self.x,tools=self.f.tools,trajectory=tr)
        write(REC/(self.tag+'.json.gz'),dict(trajectory=tr,score=score,visible=t.transcript,reason=t.reason))
        if score.get('infrastructure_errors') or score.get('agent_exception'):
            raise RuntimeError('invalid episode '+self.tag)
        app={a['atom_id'] for a in score['atom_scores'] if a['applicable'] is True}
        ok={a['atom_id'] for a in score['atom_scores'] if a['applicable'] is True and a['correct'] is True}
        assert app
        return dict(instance_id=self.x['instance_id'],applicable_atom_ids=sorted(app),
                    correct_atom_ids=sorted(ok))

def acquire(net,states,seed,pct):
    batch=[]
    for k,f in enumerate(states):
        for arm in f.units:
            if arm.n<f.counts[pct]:
                tag=f'learn-{seed}-{k}-{arm.name}-{arm.n+1:02d}'
                batch.append(Trial(f,arm,arm.ctrl.freeze(),f.train[arm.n],pct,tag))
    if not batch:return False
    interact(net,[a.turn for a in batch])
    # Freeze the learned next state before any scoring. No verifier feedback or test records.
    details=teach(net,[t.evidence() for t in batch])
    for t,stats in zip(batch,details,strict=True):
        row=t.score()
        write(OUT/(t.tag+'.json'),dict(**stats,stop=t.turn.reason,calls=t.turn.ncalls,
             solved=row['applicable_atom_ids']==row['correct_atom_ids']))
    return True

def evaluate(ds,net,states,seed,pct):
    batches=[]
    turns=[]
    for k,f in enumerate(states):
        for arm in f.units:
            assert arm.n==f.counts[pct]
            tag=f'{seed}-{pct:03d}-{k}-{arm.name}'
            snap=arm.ctrl.freeze()
            batch=[Trial(f,arm,snap,x,pct,tag+'-'+str(i)) for i,x in enumerate(f.tests)]
            turns.extend(t.turn for t in batch)
            batches.append((f,arm,snap.complete_state_hash,tag,batch))
    # Only independent simulator instances and immutable strings reach generation.
    interact(net,turns)
    for f,arm,digest,tag,batch in batches:
        rows=[t.score() for t in batch]
        assert arm.ctrl.freeze().complete_state_hash==digest
        observed={v for x in f.train[:arm.n] for v in x['reference_atoms']}
        cell=dict(family_id=f.key,source_id=ds.family(f.key)['source_id'],checkpoint=pct,
                  acquisition_count=arm.n,reference_atoms=ds.reference_atoms(f.key),
                  observed_reference_atom_ids=sorted(observed),artifact_snapshot=SNAP,
                  tests=rows,infrastructure_errors=[])
        report=build_evaluation_report([cell])
        write(REC/(tag+'-report.json.gz'),report)
        order=sorted(range(len(rows)),key=lambda i:f.by_id[rows[i]['instance_id']])
        c=[len(rows[i]['correct_atom_ids']) for i in order]
        y=[len(rows[i]['applicable_atom_ids']) for i in order]
        full=[int(a==b) for a,b in zip(c,y)]
        assert len(full)==5 and abs(report['pooled']['fsr']-sum(full)/5)<1e-8
        assert abs(report['pooled']['amr']-sum(c)/sum(y))<1e-8
        write(OUT/(tag+'.json'),dict(seed=seed,checkpoint=pct,n=arm.n,arm=arm.name,
              family=f.key,level=f.level,full=full,correct=c,applicable=y,
              fsr=sum(full)/5,amr=sum(a/b for a,b in zip(c,y))/5,pooled=sum(c)/sum(y),
              calls=[batch[i].turn.ncalls for i in order],
              stop=[batch[i].turn.reason for i in order]))
    log(seed=seed,checkpoint=pct,cells=len(batches),episodes=len(turns),meters=net.meters)

def persist(net,states,seed,idx):
    data=[[dict(n=a.n,state=a.ctrl.get_state()) for a in f.units] for f in states]
    write(REC/'resume.json.gz',dict(seed=seed,idx=idx,states=data,meters=net.meters))

def restore(net,states,data):
    for f,stored in zip(states,data['states'],strict=True):
        for a,state in zip(f.units,stored,strict=True):
            a.ctrl.set_state(state['state'])
            a.n=state['n']
            assert a.ctrl.freeze().attempted_acquisition_count==a.n
    net.meters=data['meters']

@torch.inference_mode()
def main():
    torch.manual_seed(300)
    torch.set_num_threads(4)
    ds=Dataset(H/'input')
    cohort=read(H/'cohort.json')
    assert len(cohort)==9 and sorted(x['family'] for x in cohort)==ds.family_ids()
    texts=[opening(visible_task(i)) for f in ds.family_ids()
           for split in ('acquisition','test') for i in ds.instances(f,split)]
    assert len(texts)==177
    enc=FrozenEncoder(Path('trial302/assets'),texts)
    torch.cuda.empty_cache()
    net=Policy()
    resume=read(REC/'resume.json.gz') if (REC/'resume.json.gz').exists() else None
    for seed in SEEDS:
        if resume and seed<resume['seed']:continue
        states=[Family(ds,c,seed,enc) for c in cohort]
        start=0
        if resume:
            assert resume['seed']==seed
            restore(net,states,resume)
            start=resume['idx']
            resume=None
            log(restored=seed,idx=start)
        for idx,pct in enumerate([0,25,50,75,100]):
            if idx<start:continue
            while acquire(net,states,seed,pct):
                persist(net,states,seed,idx)
                log(seed=seed,toward=pct,train=sum(a.n for f in states for a in f.units))
            evaluate(ds,net,states,seed,pct)
            persist(net,states,seed,idx+1)
    cells=len(list(OUT.glob('??-???-?-*.json')))
    training=len(list(OUT.glob('learn-*.json')))
    assert cells==540 and training==1584
    write(OUT/'done0.json',dict(cells=cells,training=training,tests=cells*5,
          episodes=training+cells*5,meters=net.meters,
          peak_allocated=torch.cuda.max_memory_allocated()))
    log(complete=True,cells=cells)

if __name__=='__main__':
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
