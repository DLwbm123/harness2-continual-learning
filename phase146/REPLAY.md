# 角色关系实验的复算

[结果](RESULTS.md) · [主测方案](README.md) · [补充方案](SUPPLEMENT.md) · [匿名记录](recorded/NOTICE.md)

## 公开复算

从本仓库根目录运行下面的脚本。前两步只需 Python 和 NumPy，图表另需 Matplotlib 及中文字体。

```bash
python3 phase146/report.py
python3 phase146/tables.py
python3 phase146/figure.py
```

[统计代码](report.py)先核实顺序、各批宽度、填充、选择数量、未写入时的一致性，以及三个已有分支和[阶段 143](../phase143/recorded/NOTICE.md)各旧题终点预测的整段对错。计算对话配对差值时先合并学习顺序，随后按操作等权。沿用[阶段 134](../phase134/analyze.py)操作重抽 4,000 次，种子 123570。固定操作内重抽对话 4,000 次，种子 123571。主组与复核组分别判断。合并行仅描述两组共享评分材料上的变化。[分组表](TABLES.md)使用未舍入输入。角色误报率和漏报率按符合条件的回合与角色对汇总。

## 私有材料与单卡运行顺序

依照[阶段 143](../phase143/REPLAY.md)准备本机训练分区、既有候选与训练探测、旧生成输入及中性特征。老材料只读。使用原有 env.sh 和[资源控制器](../phase64/control.py)。四个目录 trial146 至 trial149 使用同一 [start.sh](start.sh) 和 deadline。截止时刻为 runs/phase146/start 中首次制备 Unix 整秒加 5,400。工作目录根下以 `bash trial146/start.sh 146` 启动，之后顺序替换两个序号。每段成功结束后再继续。

1. 本机执行 [split.py](split.py)。按任务结构固定十项操作，以服务名和实际调用确定第二项服务的第一个连续用户片段，至首次调用，最多八轮。每项随机抽 22 段，种子为 146000 加操作编号。此前 1,579 条记录全部排除。切分只看用户发言、服务标识和调用操作，不看给值状态、调用参数或验收分数。发往 trial146 的 inputs.json 只含可见对话及模式。评分定位 local_ids.json 留在本机。
2. trial146 将[前向程序](../phase128/forward.py)命名为 experiment.py。使用 [views.py](views.py)、[pairs.py](pairs.py)、[grammar.py](../phase143/grammar.py)，另将[旧提取器](../phase143/views.py)命名为 support.py。提取历史追问和三种回复判读，使用阶段 141 的无 GT 候选记录。仅当训练操作本身有配对角色时生成。每条正负对都检查固定角色与另一侧是否按计划变化。相同文本只编码一次。预编码不决定写入。
3. trial147 与 trial148 使用[学习程序](learn.py)命名为 experiment.py，配合 [isolate.py](isolate.py)、[config.py](config.py)。既有源码按下表放置。

|目录中的名称|源码|
|---|---|
|earlier.py、grammar.py|[阶段 143 生成库](../phase143/learn.py)、[角色表](../phase143/grammar.py)|
|transfer.py、settings.py|[阶段 140 监督选样](../phase140/learn.py)、[配置](../phase140/settings.py)|
|archive.py、rules.py|[阶段 137 仲裁](../phase137/learn.py)、[设置](../phase137/rules.py)|
|prior.py、arms.py|[阶段 134 读出](../phase134/learn.py)、[系数](../phase134/arms.py)|
|signals.py、schedule.py|[弱监督](../phase131/signals.py)、[学习顺序](../phase125/schedule.py)|

4. trial147 先运行八个无 GT 分支。对每条经验的 m 行输入，同时将特征和目标乘以 1/√m。普通学习、完整原纠错和上轮完整规则与阶段 144 的已有输出核对。回收后运行 [validate.py](validate.py) 核实写入位置、时点、剂量与封存状态，再提供训练探测 probe.npz 给 trial148。只允许来源与当前之间三个操作各八段探测监督选样。按当前保留关系分支试写后的整段净收益选零、一或两条。并列时依次偏好改善操作多、退步操作少、写入数量小和阶段 140 固定的优先序。GT 三支共享此选择。旧文件在同一账户中，隔离依赖执行顺序、输入文件与代码的读取范围。
5. 两个作业分别用独立 CPU 进程复核 12,849,408 个终点字段判断，零差异。Woodbury 追加与显式重新拟合的抽查权重偏差最大约 1.13 × 10⁻¹²。本机执行 [local_score.py](local_score.py)，核验两个作业封存顺序、重建全部 512 个窗口的监督选择、比对位置与学习验收隔离，之后读取本地给值标注。全部 1,799 条记录互异。真实状态逐字段检查，每轮预测对已给标记累计取或。
6. 看到主测后，先登记[补充复核](SUPPLEMENT.md)。执行 [first.py](first.py) 按相同十项操作取阶段 71 内部留出，剔除规范化用户发言重叠的首段。将 first/inputs.json 送到 trial149，配合 [supplement.py](supplement.py) 命名为 experiment.py、[frozen.py](frozen.py)、[旧中性视图](../phase140/views.py) 命名为 views.py 和 [forward.py](../phase128/forward.py)。只加载 147、148 保存的终点权重和 149 的中性向量，复算 2,992,000 个判断。验证两种矩阵批次形状给出一致的二元结果。执行 [supp_score.py](supp_score.py)，再运行 report.py、[sides.py](sides.py)、tables.py 和 figure.py。后两类角色复核均不进入选样。
7. 每段回收 exit1、budget.json、storage.jsonl、run1.log、complete.json 到 runs/phase146 下相应数字目录。146 另回收 bank.npz、bank_info.json、index.npz。147 与 148 另回收 pos0.npz、pos1.npz、out0.npz、out1.npz。149 另回收 index.npz、closed.json、out0.npz、out1.npz。仅公开匿名命中标记、小型统计与审计记录。

## 资源

[资源记录](recorded/resources.json)显示 pro5000 物理 GPU 2 在四段中串行使用。主测从首次制备到退出约 115 秒，加上中间本机分析和补充推断共 299 秒，未计后续报告与发布。工作目录由 47,154,425,856 增至 47,215,599,616 字节，增量 **61,173,760 字节**，与四个作业目录实际占用之和相同，未重复复制模型。磁盘可用空间保持在 11 TB 以上。四段退出码为零，GPU 已释放。
