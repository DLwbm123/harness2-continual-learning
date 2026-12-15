# 复算清单

## 匿名统计

在仓库根目录运行，统计只需 Python 与 NumPy。

```bash
python3 -B phase210/report.py
python3 -B phase210/mechanisms.py
python3 -B phase210/presummary.py
python3 -B phase210/confirmation_report.py
python3 -B phase210/signals.py
python3 -B phase210/coverage.py
python3 -B phase210/tables.py
```

s编号_组号.npz 的数据与[前次协议](../phase169/REPLAY.md)相同，仅含整段通过与否、匿名顺序及训练侧聚合量。维度依次为两种目标、64 个顺序、候选、必要时的两种分批、操作和对话。pretransfer 是第六七项末的两次测量，时间轴放在顺序后。old_vector 依次是最终旧八项、来源项、前七项净遗忘、对变错、错变对，再接第七项和第八项各自的学前、学后、差分。interval 的 each 是每操作均值。配对重抽仅衡量操作维度的波动。

sources.json 同时报告全部、触发教学、可匹配、严格匹配和两组各自分数。RF/RZ/RH 是两次匹配抽取的事先等权分数。正式匹配比较用 paired 与 strict。训练侧指标见 [probe.py](probe.py) 与 [write.py](write.py)，不包含供评分的真实状态。

## 执行环境

新轮继承[原生运行器](../phase169/REPLAY.md)和原来的 Qwen3-Coder-30B-A3B-Instruct-FP8 本地权重、训练缓存与操作顺序。全部 GPU 作业在相同环境串行。保留阶段 35、78、89、131、141、146、147、150、151、153、169 的原始只读依赖。每个作业从单独的 trial编号 目录运行，当前目录设为它的父目录，入口放在该目录 experiment.py。使用 [start.sh](start.sh)、[guard.py](guard.py) 和[原控制器](../phase64/control.py)，由部署端填入实际基线、截止时间、环境和磁盘探针。无外部模型调用。

- 原始数据通过 [acquire.py](acquire.py) 获取到未跟踪 runs/phase210，需设置显式 HTTPS 代理。手动准备时保持相同快照、路径及命名。[cohorts.py](cohorts.py) 只读取元数据和文本，生成每批私有输入与定位表。只有无答案的 inputs.json 上传。第 211、215 次分别生成训练构造对和估计训练响应，不需要新任务输入。
- 采集与原生回注作业复用阶段 153 的 native、inputs，阶段 169 的 capture、exact、pairs。回注用 [check.py](check.py)。训练作业复用阶段 153 的 allowed、transport、update，阶段 169 的 runner、estimate、residual、redirect、imprint、exact，及本轮 [stream.py](stream.py)。
- 本地评分只在原生复核后由 [verified.py](verified.py) 完成。score_jobs 参数为依次列出训练、复核与批名的三元组列表。原模型每条保存的部署路径用 128 个判断位置复核，在线分歧小于 2%，整批重放分歧小于 0.1%。两个阈值在前轮已冻结。旧题 O、P、F、Z、H、Hc、Pc 与阶段 196 做同轨迹校验。正式测试必须一次提交三个种子的全部六次输出，先检查训练结果和旧题一致，再访问两份答案。

|输入|制备入口|训练入口|回注|
|---|---|---|---|
|pilot|210 阶段 169 strict_capture.py，211 [source_bank.py](source_bank.py) 另需阶段 146 的 pairs.py 复制为 render_old.py|212 [sources.py](sources.py)|213 [check212.py](check212.py)|
|replica|214 [capture_next.py](capture_next.py) 与 [contrast.py](contrast.py)，215 [probe.py](probe.py) 仅使用训练部分|216 [write.py](write.py)，另带 sources、probe|217 [check216.py](check216.py)|

|制备、确认|入口和约定|
|---|---|
|218、219|索引名冲突，219 在训练前报错，保留[记录](REACTIVATE.md)。下两项使用修复后的名称|
|220、221|[catalog.py](catalog.py) 补齐模板，依赖 source_bank 和 146 的 render_old。训练侧 [prescreen.py](prescreen.py) 使用 activation、probe、write、sources 和 stream，端点观察 350 的十支训练侧行为|
|222、223|once 和 twice 各自用阶段 169 的 strict_capture.py，含去除分批顺序差异的第二套采集|
|224、226|[case224.py](case224.py) 与 [case226.py](case226.py)，初始化 350，分别使用 222、223。依赖 221 所用训练模块和 [confirmation.py](confirmation.py)|
|228、230|case228.py 与 case230.py，初始化 351，其他相同|
|232、234|case232.py 与 case234.py，初始化 352，其他相同|
|225、227、229、231、233、235|各使用 check加前一编号.py 载入紧邻训练作业的第六项和第八项系数，依赖 check 和采集模块|

训练不要带入本地评分、历史真值和定位文件。先从远端取回完成标记、预算和查验结果。训练作业还需两组 out0.npz、out1.npz，222、223 需要 primary.npz 和 secondary.npz 供排序校验。开发 A 和 B 依次调用 verified.score_jobs([(212,213,'pilot')]) 和 verified.score_jobs([(216,217,'replica')])。本地还原训练探针调用 mechanisms.summary() 和 presummary.archive(221)。正式计分统一用 verified.final_score()，它在任一组不合格时拒绝访问正式真值。数据归属及许可见 [NOTICE](recorded/NOTICE.md)。

## 正式统计

- [confirmation_report.py](confirmation_report.py) 依次合并同一种子的两批测量，然后按种子等权平均每条路径上的各操作。含对话重复的旧八项只用一份，adaptation 为第七、八项的中间两步通过率，前后两端从 before、post 提取。十个中间步骤分支的列序是 P、T、UH、UT、MT、NT、AT、ET、IT、XT。投影前的 O 不在十列内。两种目标对每一个操作给出经配对的分数而非把三次初始化视作三套新题。
- assignment 是训练端数值记录，transport 中每个分支依次为有效行剩余误差、最大相对位移、截断专家数、小分母专家数，分支顺序为 T、UT、QT、RT、JT、MT、NT、AT、ET、IT。rotation 是 UT 同函数换坐标引起的最大有效行分量误差。sensitivity 中四个顺序环和操作同时重抽 4,000 次，种子 210230。
- [signals.py](signals.py) 只使用已保存的匿名训练响应和第一种初始化。秩相关取平均秩，符号比较剔除平局，另报判别分母，时间序列依次为第六、七、八项之后。用于部署判断的只有第六项。见[补充假设](PREDICTION.md)。
- [errors.py](errors.py) 仅在本机已完成盲评后运行，需要原始标签。公开的 errors.json 矩阵行是参照，列是候选，顺序为正确、首轮多报、首轮漏报、首轮并发、后续多报、后续漏报、后续并发。可由第一行和第一列复算失去和挽回。表格脚本直接读取已生成矩阵，无需原始数据。[resources.py](resources.py) 只读取本机的私有运行日志并生成脱敏摘要。

- [rotation.py](rotation.py) 在本机把未加标签的预测逐位比较。rotation.json 的 counts 依次为两种目标、UT 对 XT/P/UH、学完第六/七/八项。每个初始化的旧题只计一次。[figure.py](figure.py) 从确认统计绘图，另需 Matplotlib 和可用中文字体。

[coverage.py](coverage.py) 是解封后对 AT 与 UT 差异的描述性拆分。coverage.json 的第一项是原本会教学的 58 条路径，第二项是原本不教学的 70 条，用路径数加权必须还原全体差值。

## 单独执行一个方案的成本

一条八项路径普通学习共 24 个适配器优化步。单独使用 UT 时，第五六项需分别推进普通、正常教学、相同输入的中性教学三条轨迹，有教学的路径额外 12 步，之后只保留一条。故每个目标、每个初始化，128 条路径由 3,072 步增加到 3,768 步，增加约 22.7%。AT 对 128 条都教学，增加到 4,608 步。一次全套对照运行还涉及共享轨迹、重复计算、合成输入制备、校准及原模型验证，实测用时不能当作单个方案的时延。八位专家每套秩 4 因子共 90,112 个浮点数，部署秩 1 的一套为 22,528 个。两者都不含冻结基座，秩 1 压缩针对末端两个词表项的判断任务。
