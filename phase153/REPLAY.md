# 复算和执行说明

[结果](RESULTS.md) · [诊断](DIAGNOSIS.md) · [各阶段问题](README.md) · [资源记录](recorded/resources.json)

## 公开数字复算

从仓库根目录运行下列程序。第一条只依赖 NumPy，按原协议复算各张表。第二条依赖 Matplotlib 和可显示中文的字体。匿名文件没有原始字段、对话、正确答案或可用于推理的模型权重。

```bash
python3 -B phase153/reproduce.py
python3 -B phase153/charts.py
```

|文件|粒度和复算入口|
|---|---|
|[adapt.npz](recorded/adapt.npz) 和 [targets.json](recorded/targets.json)|两组 × 监督条件 × 八项 × 两档步幅 × 四个检查点。前者含整段数量、逐位置统计、拟合和探测指标，列定义见 [private.py](private.py) 与 [curve_report.py](curve_report.py)。后者为 128 段拟合材料的训练目标审计汇总。|
|rank0/1.npz 和 [timing.npz](recorded/timing.npz)|秩 4 与秩 1 的原生终点，首个窗口 58 条顺序的普通、16 个单方向和一个联合方向。指标依次为新题、未学第八项、已学前七项相对正确率，三项探测改善、参数改变量平方、分差位移平方的均值、硬翻转率。参见 [time_report.py](time_report.py)。|
|[factor.npz](recorded/factor.npz)|只重分解的空白对照，1 个普通、8 个专家和 1 个联合，见 [factor_report.py](factor_report.py)。|
|match0/1.npz 和 confirmation0/1.npz|P2 两组各 64 条顺序。前者为开发题、旧题、选择及扰动。后者为同一训练的 23 项 × 24 段新题。U0 至 U3 的平均记为 U。见 [compare.py](compare.py)。|
|live0/1.npz|P3 真实全层注入。层、顺序、方法、操作、对话五个轴。层号为零基 23 和 47，每层有普通 U、直接教学 T、保留后代 K。mapping 中相同编号指相同实际参数，按到达位置索引。changes 四列依次为末层 Top-8 专家集合改变比例、硬判断变化率、绝对和均方根分差变化。见 [native_report.py](native_report.py)。|
|support0/1.npz|追加实验的 21 项 × 32 段新题。系数 beta 的最后两维为首次或第二次教学与匿名专家编号。gain、keep 分别对应完整教学、单一系数、分专家系数的复核。见 [support_report.py](support_report.py)。|
|[decisions.json](recorded/decisions.json)|[附加描述分析](decision_report.py)。首任务选步均取并列中最早一步，hindsight 用真实正确率，仅作回顾。时点交叉表的行代表弱反馈下降、相同、上升，列代表新题准确率下降、相同、上升。最后一组按是否通过复核，描述强制应用该候选的效果。|
|batch0/1.npz、errors0/1.npz|分批检查的第二布局和 672 段的匿名错误计数。见 [batch_report.py](batch_report.py)、[error_report.py](error_report.py)。|
|cross0/1.npz、switches.npz|最后 640 段的目标交叉验证。transfer 的轴为训练条件、顺序、布局、臂、操作、对话。O、T、P、F、K、Q、S、G 分别代表普通、直接教学、同秩投影、教学投影、整体复核、单系数、谱加权、谱加权复核。字段计数列见 [cross_report.py](cross_report.py)。|

布尔数组的真值代表整段对话正确。旧题按任务原编号排列，顺序单独保存在 order，零填充至 32 段，真实段数为 32、32、32、32、32、24、24、16。先在同一操作内部汇总学习顺序与对话，随后各操作等权。前七项遗忘按每个操作到达位置排除第八项，第一项与第 2 到第 7 项分别统计。新题在两组间共用，合并区间对同一操作内的两组差取平均后重抽。旧题只分别在组内重抽。配对百分位区间不把学习顺序当成独立抽样，未校正多重探索性对照。

## 私有实验环境

沿用[阶段 150 的复现条件](../phase150/REPLAY.md)，包括 SGD 训练分区、模型、阶段 131 的激活与信号、教学记录、候选库、前一轮终点和四臂的封存预测。历史目录只读。运行目录使用 trial 加作业编号。每项作业的主入口均为 experiment.py。所有作业在同一张卡上串行。缓存目录、环境和临时目录均放在已指定的数据盘。读数、GPU 索引、硬截止均需按实际新运行设置，不能直接套用历史绝对占用。

1. 将[启动器](start.sh)、[资源保护](guard.py)、[共用代码](shared.py)放入 trial153，并把原 [learn.py](../phase150/learn.py) 命名为 protocol.py。复用原 trial151/model.py、trial147 的训练信号和顺序表、trial35 的推理引擎和 trial64 的控制器。在本次私有目录保存首次制备的 Unix 时间 start，trial153/deadline 为取整后加 82,800。启动命令形如 `bash trial153/start.sh 153`，记录 run1.log。控制器独立运行并在 15 秒间隔检查磁盘与截止，入口保留 exit1。每项退出码为零且完成记录存在后才能进入下一项。
2. 作业 153 和 154 都以 [steps.py](steps.py) 为入口。先取回 153 的无标注结果，在本机运行 [audit_blind.py](audit_blind.py)。审计通过后只将产出的 train.npz 放入独立的 154 目录，其他作业不读取这份文件。在本机运行 [curve.py](curve.py)。作业 158 训练封存后另运行 [target_audit.py](target_audit.py)，仅汇总拟合材料的弱目标与真实事件。
3. 作业 155 使用 [timing.py](timing.py)，对应本机 [time_score.py](time_score.py)。作业 156 使用 [matched.py](matched.py)，另带 timing.py。对应 [matched_score.py](matched_score.py)。补充的 161 以 [factor.py](factor.py) 为入口，另带 timing.py，由 [factor_score.py](factor_score.py) 计分。该项在 159 后、160 前串行完成。
4. 作业 157 使用 [sensitivities.py](sensitivities.py)、[native.py](native.py) 和 [reverse.py](reverse.py)。作业 158 使用 [carry.py](carry.py)、native.py 和 [forward.py](forward.py)。两者均将原 [encode.py](../phase150/encode.py) 另存为 material.py，携带阶段 150 不含标注的 inputs.json 以重建对齐表，在新目录生成索引和教学视图。157 只对本次训练位置运行导数提取，158 只对实际训练探测运行复核。P3 新题没有送入这两步。
5. 本机运行 [fresh.py](fresh.py) 选取 552 段，只发送 inputs.json，定位表留在本机。作业 159 使用 [confirm.py](confirm.py)、[inputs.py](inputs.py)、native.py、matched.py、timing.py。复算 P2 每条训练轨迹，逐项检查旧题和选择与 156 一致，再在新题上重放。作业 160 使用 [deploy.py](deploy.py)、inputs.py、native.py、forward.py。只用原生模型、当前任务的参数和中性提示运行 P3 评测。未泄露训练或验收标注。全部退出后，本机运行 [native_score.py](native_score.py) 验证门槛、重复路径、位置、去重和封存顺序，再提取真实状态。
6. 本机运行 `python3 -B phase153/fresh.py 2`，另取互斥的 672 段，同样仅发送 inputs.json。作业 162 使用 [capture.py](capture.py)、inputs.py、native.py。作业 163 使用 [update.py](update.py)、[allowed.py](allowed.py)、[transport.py](transport.py)。作业 164 使用 [reinject.py](reinject.py)、capture.py、native.py 和 inputs.py。最终本机运行 [support_score.py](support_score.py)，检查原生复放、写入门槛和旧题前缀之后离线评分。
7. [分批诊断](BATCH.md)另用作业 165，以 [batch.py](batch.py) 为入口，复用 native.py、inputs.py、capture.py、阶段 150 的 material.py 与中性 inputs.json、matched.py、timing.py、update.py、allowed.py 和 transport.py。在本机用 [batch_score.py](batch_score.py) 计分。
8. 本机运行 `python3 -B phase153/fresh.py 3`，选择[跨监督目标复核](CROSS.md)专用的 640 段。作业 166 使用 [twice.py](twice.py)、inputs.py、native.py 与新的中性 inputs.json。作业 167 使用 [cross.py](cross.py)、update.py、allowed.py 和 transport.py。作业 168 使用 [review.py](review.py)、twice.py、inputs.py 和 native.py。本机 [cross_score.py](cross_score.py) 取回原布局与第二布局的匿名命中。[error_score.py](error_score.py) 只分解 672 段及相应旧题的错误类型，不参与任何训练和选择。
9. 本机在封存后运行 [switch_score.py](switch_score.py)，对比同秩投影与经验复核在两种训练条件下的原始、累计、整段变化。每段作业回收 exit1、budget.json、storage.jsonl、run1.log、complete.json，存在 out0/1.npz 和 base.npz 时一并收回，按作业编号置于本机 runs/phase153 下。最后将运行根占用、本次新增作业目录占用与可用字节数写为私有 footprint.json 的 root_used、stages、free 三个整数。运行 [resources.py](resources.py) 和公开复算命令。外部依赖与历史材料不随本次结果再次发布。

## 层内计算和误差边界

使用 vLLM 单进程 eager 模式，关闭前缀缓存。原模型读取 FP8 权重。专家增量输入为路由加权的 BF16 反量化辅助支路，原生主干只读。P3 额外记录冻结前向中后 24 层的当前词残差、混合权重和注意力所需的已旋转上下文。前缀早于修改位置，其 K/V 不受该次修改影响。当前词的 Q、K、V 以及所有后层当前词经过局部近似求导，包含归一化、旋转、分组查询注意力、跳连、专家及已有 Top-8 内部的混合权重。导数既不穿过离散 Top-8 集合选择，也不描述 FP8/BF16 的量化跳变。

训练时以原生零更新分差为截距，用每个样本的局部导数与专家增量内积拟合。验证时把增量装到真实层，继续执行后续网络、路由和原生输出头。同一位置多臂共享相同参数时只前向一次。压缩或提取导数都不需要另训分类头。换模型、不同提示长度、非二元输出或对整个序列安装更新都需要重新检验。

## 数据范围

题目来自 SGD 训练分区的第二项服务。与阶段 131 至 150 进入筛选记录的完整对话 ID 隔离，沿用阶段 146 对更早材料的规范化用户发言排重。更早实验仍可能见过同一条记录中的第一项服务。未学操作不保证用户、服务领域、意图名称或槽位名称全新。真实状态只供明确标出的 P0 监督参照、拟合信号审计和本地计分使用。弱标签依赖追问、调用时点、合成标签和先前的无标注 R/P 决定，不能等同于没有反馈。
