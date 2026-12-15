"""Tables for the first-service experiment, derived from the public outcome statistics."""
from aggregate import REC,HERE,FOCUS
from tables import val,bounds,many,pairname,table
import json


def output(d):
    lines=['# 逐项结果和冲突分析','',
        '[实验假设](README.md) · [预设对照](LOCK.md) · [结论](RESULTS.md) · [复算](REPLAY.md)','',
        '13 项各 48 段首次服务请求，只用开发分区。旧题与前一轮重复，两个学习组每组 64 条顺序。三种适配器初始化分别测量后等权，按新操作配对重抽 4,000 次。绝对成绩用百分数，变化用百分点。旧八项与来源越大越好，净遗忘和对变错越小越好。次要比较不做多重校正。']
    allocation=json.loads((REC/'allocation.json').read_text())
    behaviour=json.loads((REC/'responses.json').read_text())
    for i,v in enumerate(d['settings']):
        p=v['pairs']
        lines+=['','## '+('原弱目标','区间目标')[i],'',
                '本目标的主比较'+('通过。' if v['main'] else '未通过。')]
        table(lines,'绝对成绩','分支 新题 新题相对未适应基座及95%区间 改分批 旧八项 来源 净遗忘 对变错 错变对',
              ([k,f"{z['new']['mean']:.3f}",bounds(v['vs_initial'][k]),f"{z['alternate']:.3f}",
                *[f'{x:.3f}' for x in z['old_vector'][:5]]] for k,z in v['absolute'].items()))
        table(lines,'候选和全部机制对照','配对 新题及95%区间 操作升/降 改分批 旧八项 来源 净遗忘',
              ([pairname(k),bounds(z['new']),f"{z['new']['up']}/{z['new']['down']}",
                val(z['alternate']),*map(val,z['old_vector'][:3])] for k,z in p.items()))
        table(lines,'学习组和顺序异质性','配对 第一组及95%区间 旧终点 第二组及95%区间 旧终点 胜/平/负 新增且旧不降 旧终点下降',
              ([pairname(k),bounds(p[k]['groups'][0]['new']),val(p[k]['groups'][0]['old_vector'][0]),
                bounds(p[k]['groups'][1]['new']),val(p[k]['groups'][1]['old_vector'][0]),
                '/'.join(map(str,p[k]['wtl'])),p[k]['joint'],p[k]['old_lower']] for k in FOCUS))
        table(lines,'适配器初值与起始操作','配对 种子350/351/352 四个顺序环 去掉任一来源的范围 联合重抽区间',
              ([pairname(k),many(z[k]['new'] for z in v['seeds']),many(w['cycles']),many(w['omit_start']),
                many(w['cycle_and_operation'])] for k,w in v['sensitivity'].items()))
        table(lines,'写回之后','配对 第6/7/8项新题变化 第7项学前/学后 第8项学前/学后 旧题对变错/错变对 不计第5项的净遗忘差',
              ([pairname(k),many(p[k]['checkpoints']),many(p[k]['old_vector'][5:7]),many(p[k]['old_vector'][8:10]),
                many(p[k]['old_vector'][3:5]),val(v['old_by_order'][k]['exclude_five'])] for k in FOCUS))
        table(lines,'只看激活的58条学习路径','配对 新题及95%区间 旧终点 新题升/平/降 新增且旧不降 旧终点下降',
              ([pairname(k),bounds(z['new']),val(z['old_vector'][0]),'/'.join(map(str,z['wtl'])),
                z['joint'],z['old_lower']] for k,z in v['eligible'].items()))
        lines+=['','下表按三个初值累计。AD 在所有 128 条路径激活，其他行取有提名的 58 条。行数指带非零路由输入的判别位置。只有新任务开始和三步学习后都出现局部损失上升的信号才算持续。R 保持 D 的行数，S 等模缩放，不选择位置。保留量是每次调整前后残差模长的比值再平均。']
        for h,r in enumerate(v['diagnostics']):
            table(lines,'第'+str(h+7)+'项的冲突与投影','分支 激活路径次 有改动次 有效行 学前冲突 学后冲突 持续 选行 有效秩 保留量',
                  ([k,z['paths'],z['nontrivial'],z['active'],z['at_start'],z['at_end'],
                    z['persistent'],z['selected'],z['rank'],f"{z['retained']:.4f}"] for k,z in r.items()))
        lines+=['','下表取同样 58 次激活、每次一对的期望。提名时机由已有机制给出，随机时机只使用对应分层的总次数。两者都对比普通 P。下界是按新操作重抽所得，不覆盖所有随机分配的不确定性。']
        z=allocation['settings'][i]
        table(lines,'固定单对的等预算诊断','匹配范围 提名时机 随机期望 差值及95%区间 旧终点差 组1新题/旧题 组2新题/旧题 三个初始化新题差',
              ([lab,val(a['active']['new']['mean']),val(a['random']['new']['mean']),
                bounds(a['gap']['new']),val(a['gap']['old_vector'][0]),
                *[many([g['new']['mean'],g['old_vector'][0]]) for g in a['gap']['groups']],
                many(b['new'] for b in a['by_seed'])] for k,lab in [('conditional','同组同来源'),('group','同组')]
                for a in [z[k]]))
        table(lines,'第八项后有多少段发生变化','差值 挽回 损失 净增益 受影响路径次6/7/8 分母',
              ([pairname(key),val(q['gain'][-1]),val(-q['loss'][-1]),val(q['net'][-1]),
                '/'.join(str(v) for v in q['affected']),q['possible']] for key,q in behaviour[i]['change'].items()))
        lines+=['','受影响指至少有一段的整段通过情况发生变化。AT、AD 对照以 384 路径次为分母，其他对照以 174 路径次为分母。挽回与损失按全部路径计算百分点，可直接还原总成绩。']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    (HERE/'TABLES.md').write_text(output(json.loads((REC/'summary.json').read_text())))
