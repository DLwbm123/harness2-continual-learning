"""Typeset the frozen report from anonymous aggregate results."""
import json
from report import REC
from confirmation_report import FOCUS

LABELS=['原弱目标','区间目标']


def read(name):
    return json.loads((REC/(name+'.json')).read_text())


def val(x):
    return ('%+.3f'%x).replace('-','−') if x is not None else '—'


def many(seq):
    return ' / '.join(map(val,seq))


def bounds(q):
    return f"{val(q['mean'])} [{val(q['ci'][0])}, {val(q['ci'][1])}]"


def pairname(k):
    return k.replace('-',' − ')


def table(lines,title,fields,rows):
    lines.extend(['','### '+title,'','|'+'|'.join(fields.split())+'|','|---|'+'---:|'*(len(fields.split())-1)])
    for row in rows:
        assert len(row)==len(fields.split()),(row,fields)
        lines.append('|'+'|'.join(map(str,row))+'|')


def build(d,signals,errors):
    s=['# 官方测试分区的全部对照','',
       '[方案](LOCK.md) · [方法与结论](RESULTS.md) · [复算](REPLAY.md) · [聚合统计](recorded/confirmation.json)','',
       '20 个新操作各 48 段，旧八项共 448 段，128 条顺序，三种初始化。绝对值用百分数，差值用百分点。每条顺序、每个操作上先配对再平均，区间按操作重抽。分组以两套学习数据分开，同一组的 64 条顺序共享对话。诊断比较未作多重校正。Mavg 是 MT 与 NT 等权分数，Uavg 是 UT、QT、RT 等权分数，两者都只是比较量。',
       '', '旧终点按八项等权，来源是第一项终点。遗忘是前七项即时平均减去最终平均。对变错与错变对的分母均含所有题，二者之差等于净遗忘。负的净遗忘表示复原或后续学习带来的净收益。第五项即时参照取写回前的普通分支，另列去除第五项的结果。旧题两批完全重复，只算一次。',
       '', '判断门槛按[事先方案](LOCK.md)逐组判定。对 P 的主比较两种目标均须成功，原弱目标还要超过 O。教学分支和校准分支的额外差异不替代主比较。']
    for t,q in enumerate(d['settings']):
        p=q['pairs']
        s.extend(['','## '+LABELS[t],''])
        s.append('本目标主检验'+('通过。' if q['main'] else '未通过。'))
        table(s,'绝对成绩','分支 新题 分批复核 旧终点 来源 净遗忘 对变错 错变对',
              ([a,'%.3f'%v['new']['mean'],'%.3f'%v['alternate'],*['%.3f'%x for x in v['old_vector'][:5]]]
              for a,v in q['absolute'].items()))
        table(s,'主比较及机制诊断','差值 新题及95%区间 操作升/降 分批复核 旧终点 来源 净遗忘',
              ([pairname(a),bounds(v['new']),f"{v['new']['up']}/{v['new']['down']}",
                val(v['alternate']),*map(val,v['old_vector'][:3])] for a,v in p.items()
               if a in FOCUS or a in ('F-P','F-Z','H-P','T-P','Hc-Pc','Tc-PTc','UH-P','UF-P','UF-UZ',
                  'UT-MT','UT-NT','Uavg-Mavg','AH-P','AF-P','AT-UT','ATc-PATc','ETc-PETc')))
        table(s,'逐组变化和旧任务风险','差值 第一组新题及95%区间 旧终点 第二组新题及95%区间 旧终点 路径胜/平/负 同时受益 旧题下降',
              ([pairname(k),bounds(p[k]['groups'][0]['new']),val(p[k]['groups'][0]['old_vector'][0]),
                bounds(p[k]['groups'][1]['new']),val(p[k]['groups'][1]['old_vector'][0]),
                '/'.join(map(str,p[k]['wtl'])),p[k]['joint'],p[k]['old_lower']] for k in FOCUS))
        s+=['','同时受益要求新题提高且旧终点不降。按三次初始化平均后对 128 条路径计数。下表只计原提名触发教学的 58 条，不能与每条路径都有固定教学的方案比较覆盖率。']
        table(s,'有教学机会的子集','差值 新题及95%区间 旧终点 新题胜/平/负 同时受益 旧题下降',
              ([pairname(k),bounds(v['new']),val(v['old_vector'][0]),'/'.join(map(str,v['wtl'])),
                 v['joint'],v['old_lower']] for k,v in q['eligible'].items()))
        table(s,'新题对随机性和分区的敏感性','差值 初始化350/351/352 两批各480段 仅16个未见操作及95%区间 四个顺序环 去掉任一首项的范围 顺序环与操作一起重抽',
              ([pairname(k),many(r[k]['new'] for r in q['seeds']),many(r[k]['new'] for r in q['cohorts']),
                bounds({'mean':q['novel'][k]['new'],'ci':q['novel'][k]['ci']}),
                many(v['cycles']),many(v['omit_start']),many(v['cycle_and_operation'])]
                for k,v in q['sensitivity'].items()))
        s+=['','每个顺序环有八个起点、两个方向。四个环的联合重抽仅作敏感性分析。未见操作是与开发 A、B 都不重叠的服务与意图组合。']
        table(s,'写入后能保持多久','差值 新题第6/7/8项末 旧对变错 旧错变对 净遗忘 不计第五项净遗忘 来源终点',
              ([pairname(k),many(p[k]['checkpoints']),*map(val,p[k]['old_vector'][3:5]),
                val(p[k]['old_vector'][2]),val(q['old_by_order'][k]['exclude_five']),val(p[k]['old_vector'][1])]
                for k in FOCUS))
        table(s,'同样三步优化下的适应','分支或差值 第七项0/1/2/3步 第八项0/1/2/3步 四个采样点均值7/8 终点减起点7/8',
              ([pairname(k),many(v['mean'][0]),many(v['mean'][1]),many(v['area']),many(v['within'])]
                for k,v in q['curves'].items()))
        s+=['','同一操作上的第 0 步表示学习前。四点均值对每个采样点等权。任务位置不同，不能用第八项与第七项的绝对差证明学习速度提高。下表的错误贡献都取自八项学完后。']
        table(s,'新题首错类型的净贡献','差值 挽回 损失 首回合多报/漏报/并发 后续多报/漏报/并发 合计',
             ([pairname(k),val(sum(v['gained'])),val(-sum(v['lost'])),many(v['net'][:3]),
               many(v['net'][3:]),val(v['total'])] for k,v in errors[t].items()))
        s+=['','[补充预测诊断](PREDICTION.md)只在有训练记录的种子 350 上开展。UT 取有提名路径，ET 与其他选择仅取字段不同的路径。下表的实际变化、条件采用和逐路径理想值都以全部 128 条路径为分母。理想值要求每条旧终点不降，使用真实答案，只用于估计机会。']
        table(s,'第六项信号能否预测第八项后的新题增益','差值 路径 探针 同向/可判 秩相关 信号正时新题均值 信号负时新题均值 全采纳 仅正时采纳 旧终点变化 逐路径理想值',
             ([pairname(k),v['n'],lab,f"{r['correct']}/{r['usable']}",val(r['rho']),
               val(r['positive_mean']),val(r['negative_mean']),val(v['total_effect']),val(r['effect_over_128']),
               val(v[tag][0]['old']['effect_over_128']),val(v['maximum_at_old_floor'])]
               for k,v in signals[t].items() for tag,lab in [('contrast','合成'),('natural','自然弱')]
               for r in [v[tag][0]['transfer']]))
    s+=['','其他原始精度、逐操作均值、组内指标、两种预测信号的较晚观测以及匿名错误转移矩阵分别见 [confirmation.json](recorded/confirmation.json)、[signals.json](recorded/signals.json) 和 [errors.json](recorded/errors.json)。']
    return '\n'.join(s)+'\n'


if __name__=='__main__':
    (REC.parent/'TABLES.md').write_text(build(read('confirmation'),read('signals'),read('errors')))
