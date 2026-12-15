"""Decompose net forgetting using only the published anonymous sufficient statistics."""
from pathlib import Path
import json

def decompose(raw,arm):
    a=raw['records'][arm]
    nseeds=len(raw['seeds'])
    n=len(raw['tasks'])
    rows=[]
    for i,d in enumerate(a['old_changed']):
        denom=nseeds*raw['sizes'][i]
        lost=100*d['lost']/denom
        gained=100*d['regained']/denom
        immediate=sum(m[i+1][i]for m in a['matrices'])/nseeds
        end=sum(m[-1][i]for m in a['matrices'])/nseeds
        assert abs(immediate-end-(lost-gained))<1.e-8
        rows.append((immediate,end,lost,gained,lost-gained))
    mean=tuple(sum(x)/len(rows) for x in zip(*rows))
    assert abs(mean[-1]-a['metrics']['forgetting'])<1.e-8
    assert abs((n-1)/n*(mean[0]-mean[-1])+a['metrics']['last']/n-a['metrics']['ap'])<1.e-8
    return mean,rows

def table(raw):
    output=['|方法|旧项即时|旧项终点|对变错|错变对|净遗忘|最后一项|最终均值|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ('P','ER','F','T','J','K'):
        m,rows=decompose(raw,arm)
        q=raw['records'][arm]['metrics']
        output.append('|'+arm+'|'+'|'.join(f'{v:.2f}'for v in (*m,q['last'],q['ap']))+'|')
    for arm in ('J','K'):
        ref=raw['records']['ER']['metrics']
        c=raw['records'][arm]['metrics']
        first=.9*(c['immediate']-ref['immediate'])
        forget=-.9*(c['forgetting']-ref['forgetting'])
        last=.1*(c['last']-ref['last'])
        assert abs(first+forget+last-(c['ap']-ref['ap']))<1.e-8
        output.append(f"\n{arm} 相对 ER 的终点差值为 {c['ap']-ref['ap']:+.3f} 点，其中即时成绩贡献 {first:+.3f}，遗忘贡献 {forget:+.3f}，最后一项贡献 {last:+.3f}。")
    output.extend(['','|旧任务|回放对变错|回放错变对|回放净遗忘|J 净遗忘|K 净遗忘|',
                   '|---|---:|---:|---:|---:|---:|'])
    for i,name in enumerate(raw['tasks'][:-1]):
        v=decompose(raw,'ER')[1][i][2:]
        w=[decompose(raw,k)[1][i][-1] for k in ('J','K')]
        output.append('|'+name+'|'+'|'.join(f'{q:.2f}'for q in (*v,*w))+'|')
    return '\n'.join(output)

if __name__=='__main__':
    r=Path(__file__).resolve().parent/'recorded/results.json'
    print(table(json.loads(r.read_text())))
