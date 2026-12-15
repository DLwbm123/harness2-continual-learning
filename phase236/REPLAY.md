# 复算与模型运行

统计从[匿名输入](recorded/NOTICE.md)复算，前两步只需 NumPy。可选绘图用 Matplotlib 和系统中文字体。

```bash
python3 -B phase236/aggregate.py
python3 -B phase236/allocation.py
python3 -B phase236/responses.py
python3 -B phase236/format_results.py
python3 -B phase236/draw.py
```

## 模型与数据

- [输入](split.py)复用[前轮下载和 GPU 依赖](../phase210/REPLAY.md)，按首次服务调用提取新对话，私有文件在 runs/phase236/initial。三个队列分别为 350、351、352 的适配器初始化。八个旧操作的规模、顺序、弱信号、教学时间和第六项之前的普通及监督影子保持不变。仅 inputs.json 会随 237 传入计算端。
- 236 仅检查训练端。238、240、242 分别进行主测。训练各自把 case编号.py 置为 experiment.py，把本目录的 [experiment.py](experiment.py) 置为 program.py，另带 [rowstep.py](rowstep.py)。复制阶段 210 的 stream、sources、probe、write、activation，阶段 169 的 runner、imprint、residual、estimate、exact、redirect，阶段 153 的 allowed、transport、update。从父目录启动，沿用阶段 210 的环境、守护及截止约束。使用真实适配器梯度，训练仅优化 8 个末层专家 down_proj 的秩 4 系数，冻结路由器、主干、词表头。训练输入来自既有缓存。
- 237 的入口为 [capture_first.py](capture_first.py)。239、241、243 以各自前一号的 check编号.py 回注。均带本目录 [inputs.py](inputs.py) 以避免为空前文额外套用第二服务提示，先导入再加载阶段 169 的 capture、pairs、exact 和阶段 153 的 native。回注额外带阶段 210 的 check。每候选抽查 128 个原模型位置，全量重放缓存。检查的是存档路径和两个时点，不能外推至其他路径上的每一位。
- 在本机取回训练输出两组 out文件、采集的两种位置清单、完成标记和控制摘要，目录为 runs/phase236/编号。[audit.py](audit.py) 的 preflight() 验证训练端后才进入输入采集。主测三次都完成后，在本机运行 audit.py。检查每批、每臂、每时点的顺序、空分支、起点相等、同种子公共臂与 210 旧题一致，以及全部在线核验后，再访问这一批的真实状态。预算汇总用 [budget.py](budget.py)，与阶段 210 共用的项目基线与时限从未重置。
- 每个匿名 s编号_组号.npz 的通过指示维度见[前轮](../phase210/REPLAY.md)。checks 是两目标 × 64 顺序 × 两后续任务 × 七方案 D、I、L、R、S、HD、AD × 16 个统计值。最后一维依次是非零路由位置数、学前和学后冲突数、持续冲突数、选择位置数、有效秩、残差修正前后范数、相对修正量、保留特征空间最大投影误差检验量、所选位置剩余响应比、学习前后的一阶影响和、冲突状态改变数、全位置修正前后线性响应范数。统计的口径见 [aggregate.py](aggregate.py)。未部署的控制分支 R 和 S 借用 D 的行数或模长。S 没有选取位置。

## 计算口径

同一条路径发生教学时，保留正常与中性教学影子，学习第五、六项。之后只保留一份可学习的秩 4 适配器和一份行向量。D 的适配器梯度更新数与 UT 相同，按全 128 条计算较 P 多 22.7%。D 还需在两项新任务中各做学习前、后两次有无残差的训练位置判断，求对当前分差的偏导和最多两次小型 Gram 分解。额外残差是 8 × 768 个双精度数，即 49,152 字节，另有临时工作区。部署仍只有 22,528 个单精度系数的秩 1 适配器。实际作用限于末层单个判断位置和两个候选词的分差。它没有验证自然语言多词生成、工具调用或整套智能体。

## 补充分解

- [allocation.py](allocation.py) 用已运行的 AT 与 P 计算等预算反事实。分配在同一学习组、同一首项内按固定激活数均匀随机，覆盖每一条的概率为该层的触发率，统计是随机化分数的期望。参照[补充诊断](ALLOCATION.md)。另有按 58 条与 70 条路径的实际差值分解。
- [responses.py](responses.py) 只读公开诊断与通过指示，核对持续冲突比例、累计残差保留量，以及不同机制的挽回和损失之和是否精确还原总体均值。每种目标下有 58 × 3 次带原提名的路径测量，重复初始化不能算成 174 个独立任务。
- [availability.py](availability.py) 用既有训练分区的活跃服务标识和调用元数据清点可否在新的服务位置继续独立试验。它依赖过去学习和测试的本地定位文件。未过滤全部重复文本，也未限制连续用户片段，所以是可用数量上界。公开的 [available.json](recorded/available.json) 只含计数，不包含定位表。实际盲评的 624 段来自 dev 首项请求，和可用性清点中的其他位置无关。

- [breakdown.py](breakdown.py) 在评分后用本机原始标注检查首次错误类型和两种服务都有的五个操作，使用的混淆矩阵行列定义见[前轮](../phase210/REPLAY.md)。公开 [breakdown.json](recorded/breakdown.json) 只保存合并矩阵和五项匿名增量，用于描述误差。244 的无标签分歧定位见 [CHECK.md](CHECK.md)。
