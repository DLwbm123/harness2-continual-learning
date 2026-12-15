"""Publish all branches and denominator-aware checks, without rounding inputs to the analysis."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
PUB=HERE/'recorded'
NAMES=dict(O='普通学习，秩 4',P='普通学习，同秩 1',F='完整教学',Z='相同输入，目标置为 0.5',
           K='成对排序教学',H='P 加 F 与 Z 的因子差',R='上下文绝对收益估计',S='前瞻选择',T='即时选择',
           A='在 P 上仿射模拟 S',N='从 S 扣除 A 相对 P 的变化',C='S 持续校准',
           P0='P 用 H 的初始截距',F0='F 写入时校准',Z0='Z 写入时校准',H0='H 写入时校准',
           R0='R 写入时校准',S0='S 写入时校准',Pc='P 用 H 的更新截距',Fc='F 持续校准',
           Zc='Z 持续校准',Hc='H 持续校准',Rc='R 持续校准')
KEYS=['S-P','S-O','S-T','S-R','S-F','S-A','T-P','F-P','F-Z','Z-P','K-P','R-P','R-F','H-P',
      'H-F','H-O','H0-P','H0-P0','H0-H','H0-F0','H0-Z0','Hc-P','Hc-H0','Hc-Fc','Hc-Pc']
def read(name):
    return json.loads((PUB/name).read_text())


def delta(x):
    return f'{x:+.3f}' if abs(x)>.0005 else '0.000'


def ci(a):
    low,high=a['ci']
    return f"{delta(a['mean'])} [{delta(low)}, {delta(high)}]"


def main():
    data=read('joint.json')
    arms=data['arms']
    assert set(arms)==set(NAMES)
    batches=[read(f's{n}.json')[0] for n in (196,199)]
    items=['# 两批独立复核的完整结果','',
           '[结论](RESULTS.md) · [事前方案](CONFIRM.md) · [统计程序](joint.py) · [原始精度的统计量](recorded/joint.json)','',
           '两批分别为 10 项 × 36 段、10 项 × 24 段。先合并相同操作内的对话，再对 11 项操作等权。操作权重不同，合并分数不等于两批均值。'
           '新题和旧题均以整段正确率衡量，所有字段和轮次都要正确。未标单位的绝对值为百分数，差值、净遗忘为百分点。'
           '旧终点按八项平均。净遗忘为前七项各自刚学完减最终，负值表示净恢复。首项至第五项刚学完是普通秩 4，第六至八项为当前部署分支。','',
           '前九行是单套参数部署。A、N、C 以及后缀 0 和 c 含有额外评分操作。校准用前六项训练探测，后缀 0 固定第六项末截距，c 在每次学习后重新估计；C 与 Sc 同义。P0、Pc 减去的是 H 的相同截距。不同候选的训练期计算量不等。','']
    for t,name in enumerate(('原弱目标','区间目标')):
        r=data['settings'][t]
        avg=r['average']
        items+=['## '+name,'','|分支|部署|360 段|240 段|合并|改分批|旧终点|净遗忘|',
                '|---|---|---:|---:|---:|---:|---:|---:|']
        for i,arm in enumerate(arms):
            v=[z[str(t)]['average']['new'][i] for z in batches]+[avg[k][i] for k in ('new','shift','endpoint','all7_forget')]
            items.append(f'|{arm}|{NAMES[arm]}|'+''.join(f'{q:.3f}|' for q in v))
        items+=['','### 配对差值','',
                '前两列各自对应一组学习顺序。区间按操作重抽 4,000 次，未校正多重比较。旧终点和净遗忘只报告两组的平均差值，各组旧题区间在统计文件中。','',
                '|比较|组一新题|组二新题|合并新题与 95% 区间|改分批|旧终点|净遗忘|',
                '|---|---:|---:|---:|---:|---:|---:|']
        for key in KEYS:
            p=r['pairs'][key]
            a,b,c=p['new']
            old=[np.mean([q['mean'] for q in p[k]]) for k in ('endpoint','all7_forget')]
            cols=[delta(a['mean']),delta(b['mean']),ci(c),delta(p['shift'][2]['mean']),*map(delta,old)]
            items.append('|'+key+'|'+'|'.join(cols)+'|')
        items+=['','### 各时点相对 P 的新题差值','','|方案|第六项写入|第七项后|第八项后|',
                '|---|---:|---:|---:|']
        for arm in arms:
            if arm!='P':
                path=r['pairs'][arm+'-P']['path']
                items.append('|'+arm+'|'+'|'.join(delta(v[0]) for v in path)+'|')
        items+=['','### 净遗忘的构成','',
                '对前七项分别比较刚学完和最终的整段判断。净遗忘等于由对转错减去由错转对。','',
                '|方案|刚学完|最终|由对转错|由错转对|净遗忘|','|---|---:|---:|---:|---:|---:|']
        for a in ('O','P','F','Z','S','T','R','H','H0','Hc'):
            vals=[avg[k][arms.index(a)] for k in ('all7_post','all7_final','all7_lost','all7_recovered','all7_forget')]
            items.append('|'+a+'|'+'|'.join(f'{v:.3f}' for v in vals)+'|')
        items+=['','### 单项操作的影响','',
                '按 11 项操作的配对差值计数。每次排除一项、保留其余十项等权，展示均值变化范围。该附加检查只用于描述稳定性，不替换预定区间。','',
                '|比较|上升|不变|下降|排除一项的最小值|最大值|','|---|---:|---:|---:|---:|---:|']
        for key in ('S-P','S-T','S-F','F-Z','H-P','R-P','H0-P','H0-P0','Hc-P'):
            d=r['pairs'][key]['new'][2]
            lo,hi=d['omit_one']
            items.append(f"|{key}|{d['up']}|{11-d['up']-d['down']}|{d['down']}|{delta(lo)}|{delta(hi)}|")
        items+=['','### 前瞻与即时判断','',
                '仅 58 条有材料顺序会产生不同候选。选项次数由左至右依次是 P、F、Z、K、H、R。方向正确数按每条有材料路径与五个非 P 候选的组合计算，预测或实测平局均剔除。'
                '旧题下降为选中候选旧终点低于 P 的顺序数。双目标达标为新题提高且旧终点不降的顺序数。该表是描述性审计，共用顺序的候选不独立。','',
                '|选择|选项次数|新题方向正确|旧题方向正确|旧题下降|双目标达标|','|---|---|---:|---:|---:|---:|']
        q=r['quality'][0]
        for key in ('S','T'):
            a=q[key]
            counts=' / '.join(map(str,a['selected']))
            ratios=[f"{a[k]['agree']}/{a[k]['comparable']}" for k in ('new_sign','old_sign')]
            items.append(f"|{key}|{counts}|{ratios[0]}|{ratios[1]}|{a['loss']}|{a['joint']}|")
        items+=['','把 S 相对 T 的变化按选择变化拆开。贡献是该组顺序的整段差值之和除以所有 128 条顺序。','',
                '|从即时到前瞻|顺序数|对 S−T 的贡献|','|---|---:|---:|']
        for key,label in zip(('back_to_P','away_from_P','other'),('改为无教学','由无教学改为其他方案','两个非 P 方案间切换')):
            a=q['switches'][key]
            items.append(f"|{label}|{a['count']}|{delta(a['points'])}|")
        items+=['',f"按顺序事后看答案且旧终点不降，六候选中平均可达 {delta(q['safe_best'])} 点。取消逐路径约束则为 {delta(q['best'])} 点。两者都只对本次候选集有效。",'']
    (HERE/'TABLES.md').write_text('\n'.join(items)+'\n')


if __name__=='__main__':
    main()
