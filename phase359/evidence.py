from collections import Counter,defaultdict
from statistics import mean
def mix(cal,val):
    def data(z):return {(v['idx'],v['t'],v['rep']):(v['final'] if not v['stop'] else 0) for v in z['runs']}
    f=data(cal);v=data(val);out=defaultdict(Counter);g=defaultdict(list)
    for x in cal['paths']:
        n=x['length'];i=x['idx'];j=x['stage']
        for name,t in [('before',0),('exposed',1),('carrying',2),('last',n-1),('released',n)]:
            a=[f[i,t,r]for r in range(4)];b=[v[i,t,r]for r in (4,5)]
            good=a.count(4)
            for k in [str(j),'all']:
                out[k,name].update(dict(n=1,hit=good,mixed=int(0<good<4),progress=int(min(a)!=max(a)),
                    flat=int(min(a)==max(a)==0),retest=int(min(b)<4 and max(b)==4),nonempty=int(not(j==3 and t==n))))
            if j==1:g[good].append(int(min(b)<4 and max(b)==4))
    return {'by_position':{x+'_'+k:dict(y)for (x,k),y in out.items()},'replicate':{str(k):[sum(y),len(y)]for k,y in sorted(g.items())}}

if __name__=='__main__':
    from pathlib import Path
    import json
    z=json.loads((Path(__file__).resolve().parent.parent/'phase357'/'recorded/summary.json').read_text())
    print(json.dumps(mix(z['calibration'],z['validation']),sort_keys=True))
