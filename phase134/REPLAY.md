# 复算和复现记录

[结论](RESULTS.md) · [全部分组结果](TABLES.md) · [运行前登记](README.md) · [数据授权](recorded/NOTICE.md)

## 在公开仓库中复算

在仓库根目录执行以下命令。前两项依赖 Python 和 NumPy，绘图另需 Matplotlib 与中文字体。只复算已记录的对话结果时不需要模型、训练数据、服务器或 API。

```bash
python3 phase134/analyze.py
python3 phase134/tables.py
python3 phase134/figure.py
```

[recorded](recorded) 中的 N、S、G 分别为无 GT、仅历史候选及探测用 GT、普通拟合也混入 50% GT。0 为主组，1 为复核组。每份 NPZ 只包含下列数组。顺序维固定为 64，各路径序号详见 [arms.py](arms.py)。

|数组|维度与含义|
|---|---|
|order|64 × 8，任务到达顺序|
|fresh|64 × 12 × 5 × 64，学完后新对话整段命中，按自然任务编号排列，有效长度 64、64、16、9、32|
|post、final|64 × 12 × 8 × 32，已用评分对话的即时和最终命中，按到达位置排列。自然编号的有效长度为 32、32、32、32、32、24、24、16|
|novel|64 × 3 × 32，只教第 5 项后、第 6 项尚未学习时，普通、单次纠错、单次直接更新三路的第 6 项命中|
|masks|64 × 3 × 4 × 8，R/P 和两套随机，四个来源各八个候选的选择|
|stats|64 × 4 × 3 × 3，按来源和选择方案统计入选、可用、与普通判断冲突的位置数|
|steps|64 × 4 × 5，直接更新在 R/P、两套随机、不投影、只教一次下各次修正的范数|
|norm|64 × 4 × 2，纠错和直接更新每次干预机会后的权重相对同监督普通读出的差范数|

[analyze.py](analyze.py) 按相同留出对话与顺序做配对，先在同一操作内按对话合并重复顺序，再让每项等权。填充位置必须为零。对任务和固定任务内对话分开重抽，各 4,000 次，种子分别为 123570、123571。两种方法各与同监督普通学习比较，报告 95% 及 97.5% 分位区间。只有 N 的两组 95% 下界同时为正才满足相应路线的登记条件。[summary.json](recorded/summary.json) 中主比较为各组各监督的 fresh 下 pairs 或 step 的 base，和随机的比较为 pairs_random 或 step_random。matched 是旧题终点，post 是旧题即时，old 是前七项保持，single 是单次教学。统计与[上一轮](../phase131/recorded)的选择和两条共同路径逐项比对。

## 基于原始材料重跑

1. 先按[阶段 131 说明](../phase131/REPLAY.md)保留固定版 Schema-Guided Dialogue 训练分区及本地记录、trial131 的中性特征与训练信号、trial132 和 trial133 的已封存选择与预测。按[既有操作顺序](../phase125/schedule.py)和[上一轮排名规则](../phase131/policy.py)，来源 s 需经历三个后续任务。R 为来源及更早操作的探测增量平均。a、b 是随后三个操作在适应前后的探测增量，P 为 b − max(a,0) 的平均。旧选择要求 R 非负、P 大于 10⁻⁸，取秩和最高的至多两段。新路径直接使用已保存的选择，复现前请勿重算或调节门槛。
2. 运行 `python3 phase134/select_rows.py`。抽样按用户文本去重，排除之前所用对话。仅携带无评价标签的 inputs.json 到前向目录。保留本地 runs/phase134 的 start、inputs.json 和 local_ids.json。两组的历史候选各 64 段，新留出各 185 段。
3. 依次在工作根目录用 [start.sh](start.sh) 启动作业，入口为 `bash trial134/start.sh 134`，后两段将路径和参数分别换成 135 和 136。每个目录含 start.sh 及相同的 deadline，值为首次制备的 Unix 秒整数加 5,400。环境复用 env.sh、[单卡控制器](../phase64/control.py)和[原有前向依赖](../phase128/REPLAY.md)，每段必须正常退出再进入下一段。
4. trial134 使用 [forward.py](../phase128/forward.py) 作为 experiment.py，加上 [views.py](views.py) 和本轮 inputs.json。对所有历史候选的用户轮次和字段先产生三种模板变体，保留原状态、尚未决定、接受任意选项。新留出使用原始中性短提示。本轮共 3,585 条编辑输入和 2,184 条中性输入。旧题直接复用上轮缓存。
5. trial135 与 trial136 使用 [learn.py](learn.py) 作为 experiment.py，另放入 [arms.py](arms.py)、[isolate.py](isolate.py)、[signals.py](../phase131/signals.py) 和 [schedule.py](../phase125/schedule.py)。trial135 不含训练标记，先跑 N。取回每一段的 exit1、complete.json、run1.log，另取学习阶段的 pos*.npz 与 out*.npz，放入本地 runs/phase134 下对应的数字目录。先运行 `python3 phase134/seal.py`。确认无 GT 预测通过后，才将上一轮只含训练位置与首次事件的 events.npz 放到 trial136 并运行 S、G。旧监督材料已存在于先前独立目录。这里保证无 GT 程序不使用监督文件，未对同用户文件系统做物理隔离。
6. 两路共享普通前缀和候选位置。纠错对按每行 0.5 权重进入正则为 0.01 的累计岭回归，Woodbury 计算和显式追加行求解的抽查误差小于 2.4 × 10⁻¹²。直接更新将残差绝对值截到 0.5，用普通适应的加权设计矩阵 X 对梯度方向 d 做岭投影 d − Xᵀ(XXᵀ + 0.01 I)⁻¹Xd。沿该方向做非负正则线搜索，增量范数不超过普通参数本步变化的 10%。只保留累计修正，下一步仍可使用新的普通增量。两个随机种子与主分支入选数相同，未强求可用位置相同。
7. 每段学习均在独立 CPU 进程中仅用读出权重和中性特征检查终点预测。所有学习完成后运行 `python3 phase134/evaluate.py`。先验证无 GT 和监督顺序、位置、掩码和公共对照，再读取本地评价状态。每个字段从首次预测为已给值起保持该状态，整段各轮各字段全部正确得一分。抽查记录见 [audit.json](recorded/audit.json)。新旧评分对话与 384 段训练对话的原始位置无交叉。
8. 仅用于事后核查。在服务器工作根目录以 CPU 执行 [audit_candidates.py](audit_candidates.py)，将标准输出保存到本地 [candidates.json](recorded/candidates.json)。仅读取已封存的训练材料及预测，独立重建普通读出前缀，检查最终普通权重、每次选择和冲突数。每组数组依次对应 R/P 与两套随机选择。随后本机运行 `python3 phase134/diagnose.py` 核查新留出上的给值时刻与对话进退，写入 [diagnosis.json](recorded/diagnosis.json)。最后按本页首节生成统计、表格和图。诊断没有回写训练或筛选过程。

## 资源

[三个作业的用量摘要](recorded/resources.json)显示，使用一张 RTX PRO 5000 72GB，前向、无 GT 和 GT 对照分别占用约 52.7、14.1、27.6 秒。首次制备至末段退出共 315.14 秒，包含中间代码和校验时间。三段退出码均为 0。前向使用本地已有模型，5,769 个提示共 400,795 个输入词元。GPU 已释放，未调用付费 API。

工作目录从 47,002,669,056 增至 47,069,192,192 字节。新增 **66,523,136 字节**，等于三个新目录实际分配空间之和。控制器每 15 秒采样，观测最低可用空间超过 11 TB。整个目录低于 48 GB，新增低于 50 GB。原始对话、定位信息、逐轮真值、逐字段预测、特征、权重和含路径的日志只保留在私有环境。
