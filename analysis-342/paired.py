"""Expose enough anonymous values to audit the statistics without the input program."""
from pathlib import Path
import json
from statistics import mean,stdev
from math import sqrt
from scipy.stats import ttest_rel,wilcoxon,t

def pack(folder):
    data=[]
    for f in sorted(folder.glob('*.json')):
        trial=json.loads(f.read_text())
        a,seed,n,sparse,_,_=trial['job']
        x=trial['metrics']
        # The individual goal scores are derived probabilities. No parameters, observations or actions.
        data.append([a,seed,n,int(sparse),x])
    return data

def compare(data):
    result={}
    for label,sp in [('sparse',1),('progress',0)]:
        runs={(a,i):x['final'] for a,i,n,v,x in data if v==sp and n==300 and 200<=i<220}
        def values(arm):return [runs[arm,s] for s in range(200,220)]
        f=values('full');d={}
        for arm in ('kl','kl_base','gpi_kl'):
            b=values(arm)
            diff=[y-x for x,y in zip(b,f)]
            m=mean(diff)
            h=t.ppf(.975,len(f)-1)*stdev(diff)/sqrt(len(f))
            d[arm]=dict(delta=m,p_paired_t=float(ttest_rel(f,b).pvalue),bounds=[m-h,m+h],
                        p_wilcoxon=float(wilcoxon(f,b).pvalue))
        result[label]=d
    return result

def verify():
    import summarize
    r=Path(__file__).resolve().parent/'recorded'
    data=json.loads((r/'scores.json').read_text())
    for main,filename in [(True,'original'),(False,'variants')]:
        rows=[dict(job=[a,i,n,bool(sp),.003,.3],metrics=x) for a,i,n,sp,x in data if (i<400)==main]
        assert len(rows)==(200 if main else 456)
        saved=json.loads((r/(filename+'.json')).read_text())
        assert summarize.stats(rows,not main)==saved
    print(json.dumps(compare(data),indent=2))

if __name__=='__main__':verify()
