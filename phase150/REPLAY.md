# 复算与私有运行

[结果](RESULTS.md) · [事前方案](README.md) · [资源](recorded/resources.json)

## 匿名复算

在仓库根目录执行。统计仅依赖 NumPy。第二条需要 Matplotlib 以及中文字体。

```bash
python3 -B phase150/report.py
python3 -B phase150/figure.py
```

[报告程序](report.py)复核顺序、对照的前缀一致性、末项零间隔结果、填充位、未写入顺序、筛选数和遗忘分解。对同一对话先合并 64 种顺序，随后操作等权。前七项的计算排除该操作被排在最后的八条顺序。两组学习材料互斥，新题相同，按同一操作的两组平均差值重抽。每组第八个操作的身份不同，旧任务只分别报告组内区间。固定随机种子 123570，重抽 4,000 次。所有百分点在舍入前相减。

`recorded/group0.npz` 与 `group1.npz` 为匿名记录。按顺序排列的 64 行使用[原顺序表](../phase125/schedule.py)。下表中操作轴按原编号，保留 order 表示实际学习顺序。

|数组|内容|
|---|---|
|transfer、second、first|顺序 × 5 × 操作 × 对话。四支按 A/B/C/D 排列，最后一列为未适配的冻结回答。布尔值表示整段正确。主测 27 × 16。历史复核 10 × 22 和十项宽度 4、28、12、26、14、14、35、5、38、1|
|post、final、old0|前两者为顺序 × 4 × 8 × 32 的旧任务整段命中，old0 是 8 × 32 的原始模型命中。有效宽度为 32、32、32、32、32、24、24、16|
|counts、keep|每条顺序在第 5、6 项的教学数量，以及每个窗口八个匿名专家的选择。−1 表示跳过，0 和 1 表示首、次方向|
|diag|顺序 × 窗口 × 专家 × 方向 × 5，分别为奇异值、加权激活能量、R、P、是否合格。没有教学时填零|
|norms|差分的整体范数、首方向以外的范数、分解后投影复核残差|

## 从私有输入重跑

1. 依照[阶段 146](../phase146/REPLAY.md)保留原单卡环境、模型、SGD 训练分区、先前训练信号和中性视图。阶段 131、141、146、149 的既有产物只读。本机执行 [prepare.py](prepare.py)。沿用可见输入池，为新样本加上同一会话的前文。定位表仅保存在本机。
2. 在既有运行根目录建 trial150、trial151、trial152，首次制备的整秒加 5,400 写入 trial150/deadline。沿用原 env.sh 与 [trial64 控制器](../phase64/control.py)。将 [start.sh](start.sh) 放入 trial150。按序运行 `bash trial150/start.sh 150`、`bash trial150/start.sh 151`、`bash trial150/start.sh 152`，各自将输出放入相应目录的 run1.log。前一段退出码为零再继续。控制器检查根目录累计容量、挂载、剩余时间与显存。
3. trial150 的 experiment.py 使用 [encode.py](encode.py)，另送入本地生成的 inputs.json。复用[冻结前向](../phase35/engine.py)和[合成库](../phase146/views.py)。只把型别兼容的纠错渲染成角色对，其余按原始教学方式生成两行。对主测与历史复核各自构造中性提示。下游缓存的 z 已含 Top-8 路由权重。FP8 主分支由 vLLM 执行，原 gate/up 权重反量化后用 BF16 重算辅助分支。保留私有 index.npz、head.pt、各块张量。
4. trial151 放入 [model.py](model.py)，将 [learn.py](learn.py) 命名为 experiment.py。复用 trial147 中的 [signals.py](../phase131/signals.py) 和 [schedule.py](../phase125/schedule.py)。无 GT 参数固定为 False，即关闭加载真实标注。训练按风险加权的 Y/N 二元交叉熵，使用 FP32 的可微分分数。普通与经验更新以同一参数为起点，分别拟合。用 QR 和小矩阵 SVD 计算差分方向。重新截断到秩 4 后，在等价分解中把输入因子旋转至靠近旧因子的坐标。独立影子分别裁剪梯度，优化器状态按任务重置。只用实际到达的后续任务检查保留及可塑性。正式判定恢复 BF16 加法与原生归一化。封存两组的终点、刚学完的预测和固定第一个顺序的重载参数。
5. trial152 的 experiment.py 使用 [verify.py](verify.py)。该程序仅用部署参数和中性输入，调用[独立逐专家实现](../phase35/adapter.py)复算，并按原批次边界在主测均匀取八批，每批 16 个位置，将增量实际注入末层。B、C、D 的参数均可与原生输出头共同使用。
6. 每段回收 budget.json、storage.jsonl、complete.json、run1.log、exit1。150 另取 index.npz，151 取 out0.npz、out1.npz 和首次启动失败的退出记录。用 [score.py](score.py) 验证封存、时间、位置、选样门槛和数据隔离后再加载本机标注。[resources.py](resources.py) 整理控制器及当次实际测量的目录占用。跨机器重跑需要按实际目录读数填入本次观测量。原始对话、模型文件、激活、逐字段标注和原始运行日志都不进入公开记录。
