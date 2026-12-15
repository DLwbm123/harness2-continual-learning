"""Exploratory class imbalance and interference checks after all locked scores. No fitting."""
import json
from pathlib import Path
import numpy as np
from prepare import labels,tasks
from audit import load,labels as reference,ci

def analyze(r,job):
    data,seeds,arms=load(r,job)
    gold,_=reference(r)
    result={'prediction_profiles':{},'posthoc_pairs':{}}
    scores={}
    for k in arms:
        end=[]
        for i,task in enumerate(tasks):
            y=gold[i]
            preds=np.asarray([[data[s,t,k][i] for t in range(11)]for s in seeds])
            end.append(float((preds[:,-1]==y).mean()*100))
            if i==5:continue
            z=result['prediction_profiles'].setdefault(task,{})
            counts=np.bincount(y,minlength=len(labels[i]))
            assert counts.min()>0
            majority=int(counts.argmax())
            z['counts']=counts.tolist()
            z['majority']=labels[i][majority]
            z['majority_rate']=float(counts.max()/len(y)*100)
            acc=(preds==y).mean(2)*100
            by=np.stack([(preds[:,:,y==t]==t).mean(2)*100 for t in range(len(labels[i]))],axis=2)
            z[k]=dict(majority_frequency=((preds==majority).mean((0,2))*100).tolist(),
                accuracy=acc.mean(0).tolist(),balanced_accuracy=by.mean((0,2)).tolist(),
                end_per_class_recall=by[:,-1].mean(0).tolist(),
                end_predicted_frequencies=[float((preds[:,-1]==t).mean()*100)for t in range(len(labels[i]))])
        scores[k]=np.asarray(end)
    for k,other in [('K','ER'),('K','F'),('J','P'),('J','ER')]:
        delta=scores[k]-scores[other]
        result['posthoc_pairs'][k+'-'+other]=dict(avg=float(delta.mean()),ci=ci(delta),
             drop_two=float(np.delete(delta,[6,8]).mean()),two_contribution=float(delta[[6,8]].sum()/10))
    return result
if __name__=='__main__':
    out=analyze(Path('runs/phase247'),253)
    p=Path(__file__).parent/'recorded'/'diagnostics.json'
    p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for t in ['ddi','pubhealth','chemprot']:
        d=out['prediction_profiles'][t]
        print(t,d['counts'],d['majority'],round(d['majority_rate'],2))
        for k in ['O','P','ER','F','T','J','K']:
            print(k,*[np.round(d[k][u][7 if t=='ddi' else 9:],1).tolist()for u in ('majority_frequency','balanced_accuracy')])
    for k in ['O','P','ER','F','T','J','K']:
        a=out['prediction_profiles'].values()
        print(k,'mean balanced accuracy (9 tasks)',round(np.mean([d[k]['balanced_accuracy'][-1]for d in a]),3))
