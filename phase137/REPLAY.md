# 冲突仲裁实验的复算与训练记录

[结论](RESULTS.md) · [完整表格](TABLES.md) · [运行前登记](README.md) · [公开数据说明](recorded/NOTICE.md)

## 复算公开数字

在仓库根目录运行。前两项只依赖 Python、NumPy 和本仓库的数值记录。运行最后一项还需要 Matplotlib 和中文字体。

```bash
python3 phase137/report.py
python3 phase137/tables.py
python3 phase137/figure.py
```

每组一个 NPZ，文件首字母对应无 GT（N）、只裁决原有冲突的 GT（O）、历史经验和探测有 GT（S）、普通拟合也加入一半 GT（G）。0 表示主组，1 表示复核组。两个训练组对同样的 254 段新对话评分。分支次序为[固定配置](rules.py)中的普通、全接纳、仲裁、全拒冲突、两种文本均同意、试写同意、只写通过的冲突、只对冲突反转接纳。O 的仲裁列使用训练真值，其文本和试写列复用 N 的判断。

|键|维度和含义|
|---|---|
|order|64 × 8，八项训练操作的到达顺序|
|fresh|64 × 8 × 8 × 37，未训练操作整段命中，按自然任务编号排列，有效长度 37、28、23、21、21、20、18、16|
|extra|64 × 8 × 1 × 70，已学操作 Events_2.FindEvents 的同类新题|
|same|64 × 8 × 5 × 64，上轮 370 段旧题，按自然任务编号，有效长度 64、64、16、9、32|
|post、final|64 × 8 × 8 × 32，更早 448 段已用题的即时与最终命中，按到达位置排列，自然编号的有效长度 32、32、32、32、32、24、24、16|
|counts、norm|64 × 4 × 8，每次干预机会的入选纠错对数、干预后相对同监督普通读出的权重差范数|

[report.py](report.py)检查顺序、零填充、无干预时一致性、O 与 N 的共同路径、与上一轮普通及全接纳结果的对应关系。使用[原配对函数](../phase134/analyze.py)先按相同对话合并顺序，再对各操作等权计算。任务及固定任务内对话分别重抽 4,000 次，种子 123570、123571。只有一个操作时只重抽对话。主差值见 [summary.json](recorded/summary.json) 中的组号、N、fresh、over 下的 base 和 all。retention 是前七项最终减即时的变化。所有对比使用同样的任务与顺序。

[判断统计](recorded/judgments.json)中 repeated 按每次冲突计，unique 对唯一位置等权。tp、fp、fn、tn 分别为正确接纳、错误接纳、错误拒绝、正确拒绝。唯一位置的接纳权重等于它在不同顺序下冲突时通过仲裁的比例，故部分计数有小数。support 是至少接纳过一次的位置数。[训练位置统计](recorded/local_effect.json)在每个类别中依次记录普通、全接纳、无 GT 仲裁、真值裁决。由于不同顺序的决策可能不同，按类别去重的数量不能相加。公开记录提供这些诊断的汇总结果，重建逐字段判定需要下述私有运行材料。

## 重新生成实验

1. 沿用[阶段 131](../phase131/REPLAY.md) 的 SGD 固定训练分区、无 GT 和监督选择，以及[阶段 134](../phase134/REPLAY.md) 的模板对、留出特征和普通学习结果。前置作业 trial131 至 trial136 均已正常退出，复用只读缓存，不重新选择经验或改变学习率。上一轮已有训练标记只用于监督程序或事后核对，不参与 N 的任何计算。
2. 运行 `python3 phase137/select_rows.py`。只按规范化用户文本、服务和首调用选择，排除全部已用材料。不使用官方开发或测试集。八项新操作按剩余数降序、并列时按原始操作编号排列，依次为 Services_1.FindProvider、Movies_1.GetTimesForMovie、Weather_1.GetWeather、Hotels_1.SearchHotel、Services_3.FindProvider、RentalCars_2.GetCarsAvailable、Restaurants_1.FindRestaurants、Hotels_1.ReserveHotel。已学操作单列 70 段。保留 local_ids.json 在本机，服务器只接收无评分标签的 inputs.json。
3. 依次使用 [start.sh](start.sh)、[单卡控制器](../phase64/control.py) 和已有 env.sh。每段单独建目录，deadline 均为本轮首次制备的 Unix 整秒加 5,400，启动形式为 `bash trial137/start.sh 137`，后两段相应替换为 138、139。上一段正常退出并校验后才启动下一段。
4. trial137 使用 [前向程序](../phase128/forward.py) 作为 experiment.py，另放 [views.py](views.py) 和 inputs.json。对新对话生成 1,337 个中性判断。在每个候选字段位置上分别生成前缀与回看提示，各 1,195 个。用 Y 减 N 的得分差比较。两票统一换算为该轮是否已经给出该字段，第一轮一旦给出，之后的轮次均不能判作首次给值。测试只用中性视图。
5. trial138 和 trial139 都放入 [learn.py](learn.py) 作为 experiment.py、[isolate.py](isolate.py)、[rules.py](rules.py)，另放 [上一轮的 learn.py](../phase134/learn.py) 更名为 prior.py、[arms.py](../phase134/arms.py)、[signals.py](../phase131/signals.py)、[schedule.py](../phase125/schedule.py)。trial138 先单独跑 N，不含事件文件。每段取回 exit1、complete.json、run1.log 到本机 runs/phase137 下对应数字目录，学习段另取 pos*.npz、out*.npz。运行 `python3 phase137/seal.py`，通过后才将训练区的 events.npz 放入 trial139，运行 O、S、G。旧监督文件已存在于共享目录，本轮通过代码读取范围和执行时序隔离，没有物理隔离同一用户的文件系统。
6. 在第 5 至 8 项使用阶段 131 已保存的 R/P 选择，按阶段 134 的普通读出找出每段经验最小有符号间隔且间隔小于 0.5 的可用位置。每对纠错行各重 0.5。试写只增加这一对，比较普通前缀和试写权重在三个已完成中间任务上的负均方误差，使用 [Block.score](../phase131/signals.py) 所定义的首事件累计概率。N、O 只使用训练中观察到的调用点和模型推断追问。S、G 使用训练真值探测。每项改善和均值的门槛均为 10⁻⁸。正式各分支分别累积所接纳的纠错对。
7. [seal.py](seal.py) 验证时序、选择和事件计数，复算票数与仲裁路由，核对 O、N 的原始分歧及三票完全对应，核对两条共用旧路径逐字段预测。独立 CPU 进程加载中性特征和普通、全接纳、仲裁三路的最终读出，四种监督共复算 6,862,848 次判断，零差异。显式追加训练行与解析求解的抽查误差小于 7 × 10⁻¹³。
8. 所有输出封存后，本机执行 `python3 phase137/evaluate.py` 和 `python3 phase137/judgments.py`，读取评分真值与训练标记做独立核对。无训练与评价位置重叠，无缺帧或非单调字段。六段终点仍有缺失的酒店预订按真实状态照常计分，另列排除后的敏感性结果。随后在服务器工作目录用 CPU 执行 [local_effect.py](local_effect.py)，将输出保存到本地 recorded/local_effect.json。仅评估未改写的原训练字段，跳过在首次给值之后的五次无效位置。最后执行公开复算命令。

## 实际用量

[资源摘要](recorded/resources.json)和[隔离核查](recorded/audit.json)记录在一张 RTX PRO 5000 72GB 上的三段作业。前向、无 GT、监督分别约 55.3、13.0、35.8 秒，首次制备到监督作业退出共 186.86 秒，包含中间验证。3,727 个提示共 531,766 个输入词元，全部使用本地模型。三段退出码均为零，GPU 已释放。

工作目录从 47,069,192,192 增至 47,100,235,776 字节，三个新目录占用之和为 **31,043,584 字节**。控制器每 15 秒检查一次，最低可用空间超过 11 TB。实验新增远低于 50 GB，本次未调用付费 API。原始对话、实体值、评价定位、训练事件、逐轮判断、模型向量、权重和完整日志保持私有。
