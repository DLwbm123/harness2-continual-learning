# 如何复算这两条任务流

协议按先后见 [初始边界](PLAN.md)、[ScienceWorld 采集](SOURCE.md)、[模型规模检查](TEACHER.md)、[规划经验](THINK.md)、[数据库采集](SQL_SOURCE.md) 和 [冻结开发对照](LOCK.md)。幅度后续见 [训练侧假设](MARGIN.md) 和 [条件读出](SECOND.md)。数据库训练反馈的诊断见 [独立提案](AGREEMENT.md)。[执行记录](runs.json) 逐项列出代码与配置。编号是运行标识，并不表示不同随机种子。

## 运行环境

这组结果使用 Python 3.12.3、vLLM 0.10.2、PyTorch 2.8.0、Transformers 4.55.2、NumPy 2.2.6、单张 72 GB 显卡。独立统计使用 NumPy 2.2.3。4B 为本地 Qwen3-4B-Instruct-2507，36 层、隐藏维度 2560，30B 为本地 Qwen3-Coder-30B-A3B-Instruct-FP8，48 层、隐藏维度 2048。所有显卡作业串行，先核对物理 GPU 7 和可见设备的 UUID。均采用贪心解码。早期批量 vLLM 使用前缀缓存，第 278、279、281 组改用单请求并禁用前缀缓存与分块预填充。HF 组只在单次回答中复用键值。零温生成仍可能受推理批次、数值误差和环境影响，另做 A/A 复算。

从私有数据盘上一个独立目录执行。准备本地权重目录 `trial247/base` 与 `weights`，激活环境的 `env.sh`，并将运行缓存、临时目录、模型库都指向数据盘。关闭模型联网和使用统计。脚本使用项目中已有的 [守护逻辑](../phase64/control.py)。需要父目录挂载在 /data，保留 250 GB 空闲空间。运行 262 的共享时限在准备前确定，每一项仍会取同一截止时钟，不能在中途重置。不要在已有运行目录上重新初始化。

```bash
source ./env.sh
python "$SRC/stage.py" 262 81800
timeout -k 10s 750s python trial262/prepare.py 1
timeout -k 10s 750s python trial262/prepare.py 2
timeout -k 10s 180s python trial262/split.py
touch trial262/runtime.ready
CUDA_VISIBLE_DEVICES="" python trial262/verify.py
```

`SRC` 指向本目录的独立代码副本。准备脚本获取 [ScienceWorld 1.2.3](https://pypi.org/project/scienceworld/1.2.3/)、Py4J 0.10.9.9、JDK4Py 17.0.9.2 及 [BIRD 开发包](https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip)。仅提取 SQLite 文件及不含参考 SQL 的问题子集。这里使用的开发包内目录为 dev_20240627。不得把执行数据、学习库与原始轨迹一并提交到公开仓库。

## 单卡执行

按依赖关系使用 runs.json，先确认依赖已退出且输出完整。276 是未通过首次一致性检查的旧配置，复现结果时跳过，使用相同样本的 280 重新训练，再执行 277。详细说明见[修复记录](REPAIR.md)。264 为修好 Java 启动路径后的训练接口检查，生成后续所需的任务与变体索引。265、266 的原始执行与复核只作训练侧对照；267 的规划命令、268 的数据库复核分别供 269、270 提取训练特征。271、272 做双顺序开发评测。273 在同一批模拟场景检查幅度与参数形式。274 诊断文本未变的分歧，并只在训练侧收集独立 SQL 提案。275 使用 4B 重复提案筛选，沿用相同的准入条件。280、277 按[模型内部学习协议](LAYER.md)在同一 4B 的注意力层上训练、重载和独立评测。278 使用 182 个新变体计算独立对照，279 只在 [预设继续条件](CONFIRM.md) 触发时计算四个顺序的历史曲线。执行每项的命令如下，N 取该项数字编号。

```bash
python "$SRC/stage.py" "$N"
nohup setsid bash trial262/start.sh "$N" </dev/null > "trial$N/run1.log" 2>&1 &
```

每个运行目录的 budget.json 与 storage.jsonl 记录时钟及实际磁盘占用。评测逐批原子写入 packs，结束后写入 complete.json，外层另记录 exit1。每一组独立监控子进程组的截止时间。监控文件中的设备、总占用与日志不适合作为跨主机绝对复现门槛。

## 估计与复核

对涉及模拟器的 271、273 和 277，评分后可以用 `python trial262/movement.py "trial$N"` 统计动作变化。使用 `python "$SRC/compare.py" "trial$N/measures.json" "trial$N/stability.json"` 检查冻结重跑一致性。

对完成的 269 和 270 可用下列训练侧分析。第一项从伪目标计算排序变化，第二项逐任务留一。原示范词超过原首选词仍可能输给第三个词。

```bash
CUDA_VISIBLE_DEVICES="" python trial262/diagnose.py "trial$N"
CUDA_VISIBLE_DEVICES="" python trial262/boost.py "trial$N"
```

对封存后的 271、272、273、277 分别运行独立评分与统计。SQLite 对网络和文件扩展等无关操作不开放。只允许只读连接、查询语句及许可的函数。每次查询有执行时间、虚拟机指令量、行数和结果规模上限。参考查询超限也会留在错误摘要中。模拟任务只在结束后把数值交给统计。学习者可看到动作或 SQLite 的原生文本反馈，但看不到标准操作、目标进度、奖励、参考行或参考 SQL。

```bash
python trial262/grade.py "trial$N"
python "$SRC/analyze.py" "trial$N/measures.json" "trial$N/summary.json"
```

报告里的两种顺序共用评测输入。按任务配对并一起重采样两个顺序的样本，10,000 次百分位区间。正遗忘为刚学完时的分数减最后的分数，排除最后一项。早晚比较配对同一任务在两条相反序列中的不同位置，去除正中间位置。学习前、半程和末次的分差可分别判断原本能力、带入的收益与学习增量。

原始论文提供任务与问题背景，见 [ScienceWorld](https://aclanthology.org/2022.emnlp-main.775/)、[BIRD](https://arxiv.org/abs/2305.03111) 和 [Are Self-Evolving Agents Continual Learners?](https://arxiv.org/abs/2610.25858)。这里的长序列、反馈限制和读出训练单独定义，不应与官方榜单或论文原表直接相减。

## 新变体复验

第 278 组的预测全部封存后用 `python trial262/observe.py trial278` 导出本地数值，随后运行 `python "$SRC/panel.py" trial278/measures.json panel.json`。结果中的 `follow` 由登记的终点条件决定。只在条件成立时运行 279，使用同一接口并将第二份数值放在终点文件后、输出文件前。不同变体数的任务均先在各自任务内取均值，再以 23 个任务等权汇总。最后另列按例等权结果。

第 281 组按[跨主题登记](TOPIC.md)排除已经评测的变体和目标主题的所有教学记录，逐项加入固定偏好、特征置换和动作时机对照。封存后用 `python trial262/topic_summary.py trial281` 生成不含轨迹的汇总。

[figure.py](figure.py) 从 recorded/panel.json 重画终点图。[trajectory.py](trajectory.py) 从 recorded/curve.json 的逐任务计数重画早晚学习曲线，绘制前先核对原始配对差值。[evidence.py](evidence.py) 读取 recorded/panel.json 和 recorded/topics.json 绘制配对对照。可选依赖为 Matplotlib 和中文字体。

## 公开边界

[汇总脚本](summarize.py) 从以纯数字命名的作业归档子目录读取完整的完成标志、预算、运行日志和必要的训练侧记录。只发布代码、运行约束、任务级计数、资源概要和匿名统计，不发布原题、参考 SQL、数据库、逐例动作、模型输出、权重或机器日志。第 263 组因 Java 网关相对路径检查失败，未进入评测；第 264 组使用修好后的入口。求解器的 CPU 诊断与 GPU 学习采用同一删除公式，合成验证将逐条删除公式与 42 个显式重拟合解进行了比较。公开实现保留通过验证后的符号。

## 组合及保持

先完成 267 和 280，使用第 281 组相同的拆分程序。282 不读取 281 的任何预测或分数。先按上述方式执行 282。封存后检查 282 的实际耗时和剩余时限，按[预设的继续条件](COMPOSE.md)决定是否执行 283。只需终点时用 `python trial262/joint_summary.py trial282`，两阶段均成功时用 `python trial262/joint_summary.py trial282 trial283`。汇总文件位于最后一个参数目录的 aggregate.json。旧任务分析按任务等权，先在该任务有效的顺序内平均，排除每条顺序的末项。翻转次数使用实际评测次数为分母，不借顺序重复增加独立任务数。

## 补充分解

[任务主题对照表](recorded/topics_map.json) 取自 ScienceWorld 1.2.3 的 tasks.json。把 278 的面板汇总放在本目录下的 recorded/panel.json 后，执行 `python "$SRC/scope.py" trial278/measures.json trial279/measures.json` 计算逐主题移除的敏感性和逐阶段翻转。若只有 278，省略两个输入文件即可重算主题结果。这部分是评测后的解释，不用于修改任一训练分支。

第 269 组的经验文件已经存在时，先按 runs.json 准备好 278 的代码，并把 forecast.py 放到 trial262。用 `CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/trial278:$PYTHONPATH" python trial262/forecast.py trial269` 做训练侧逐任务预测。结果为 trial269/forecast.json。只需要训练侧特征，不需启动模拟器或加载模型。

把上面命令的 forecast.py 换成 coverage_probe.py，即可复算[跨组建议](COVERAGE.md)。使用同一批训练侧记录，结果写入 trial269/coverage.json。

在 281 全部结束之后，执行 `python "$SRC/overlap.py" trial281 > overlap.json` 可复算冻结复测、首步干预、后续干预、常量偏好与打乱特征的成功交集。只导出分组计数。

要复算[真实训练点的分差](METHOD.md)，在同一运行目录执行 `CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/trial278:$PYTHONPATH" python "$SRC/trace_readout.py" trial269 > trace.json`。读取训练点、规划示范和本机分词器，输出只含计数与分数变化。

第 282 组封存后可运行 `python "$SRC/decompose.py" trial282 > decomposition.json`，按两次冻结复测和单独 LoRA 的成败分解直接叠加与重估的差异。补充分析的定义和时间见[贡献边界](CONTRIBUTION.md)。

使用 `python "$SRC/horizon.py" trial278/measures.json > horizon.json` 计算首步负分、耗尽步数与继续原始轨迹时的成功率上界。该脚本只分析已封存的轨迹摘要，不继续调用模型。

## 固定更强的初始执行器

284 及 285 沿用 267 的教学记录、280 的模型状态和三行规划提示。执行次序与剩余时间条件见[增强起点检验](STRONG.md)。两组均在各自完成后独立汇总。先执行 `python trial262/planning_summary.py trial284`。若继续条件满足，完成 285 后执行 `python trial262/planning_summary.py trial284 trial285`。第一个参数一定是相同预算下带规划的参考组。按任务类型汇总 23 类，不能把两个顺序计为两份新数据。

在公开目录下用 `python starting_point.py > recorded/starting_point.json` 可从 278 和 284 的汇总重算起点覆盖，若合并 285 也会逐顺序列出。分组在 284 前确定，见[贡献边界](CONTRIBUTION.md)。

在第 282 组的公开数值生成后，执行 `python sensitivity.py > recorded/sensitivity.json`，将按整体、顺序及逐一移除主题的方式复算直接叠加与各训练对照的差距。

## 已学动作的保护诊断

第 286 组只读 267 的规划命令和 280 的顺序训练终点，依照[保护约束](PRESERVE.md)和剩余时间条件执行。运行前用二元替代列、八维随机特征的独立约束线性方程核对零空间求解，最大差小于 $10^{-7}$。用 80 个合成位置对照完整词表的首选词变化，75 个改变，全部与推理钩子一致。运行时除匹配原实验的分歧计数之外，检查训练侧约束残差。完成后读取 complete.json，保留任务级计数、两种顺序的诊断值与继续条件，不保存隐藏向量或原始示范。

第 283 组完成后执行 `python "$SRC/transitions.py" trial282 trial283 > transitions.json` 统计旧任务上直接叠加与 LoRA 单独使用的共同转变，并按末项复测及主题排除复算敏感性。只处理已封存的计数。

用 `python "$SRC/teaching_scope.py" trial267 > teaching_scope.json` 可事后复算 109 条示范中移动、提交选择和其他命令的分布，脚本读取公开的 278 任务计数以及 267 的训练侧记录，不产出新的训练标签。

## 规划上的物体操作

[训练记录来源检验](INTERACT.md)使用第 288 组，需已有的训练变体清单和本机 4B。直接使用相同单卡入口。完成后的 complete.json 包括各类选择次数、动作次数和可见状态变化计数，points.pt 是只供训练使用的特征。用同一分词器检查过命令首词分歧、后续分歧和原命令保持这三种情况，物体相关词的状态改变、重复状态及其他物体的改变分别核对。是否继续只按训练侧准入条件和原时钟判断。

执行 `python ability.py` 从公开的规划结果和任务主题生成同一批 92 题的主题完成率图。绘图时复核每个分支的总体与各主题统计一致。

原版 289 和修复版 291 的统计都在修复版判断结束后执行。288→289 仅为保留偏差记录，正式重跑这一项使用 290→291，见[过滤修复](CORRECTION.md)。训练的命令选择与示范成败独立，额外询问不进入新场景的执行过程。按 runs.json 生成入口并在退出后核对上游 gate，若为假或时间不足就跳过相应的评测。仅当来源和场景均完整时可复算。

```bash
CUDA_VISIBLE_DEVICES="" python "$SRC/candidate_audit.py" trial288 trial290 > candidate_audit.json
python "$SRC/heldout_summary.py" trial289 > original_holdout.json
python "$SRC/heldout_summary.py" trial291 > corrected_holdout.json
```

候选审查读取私有训练点，写出固定的首词统计。留出统计的场景数不等，先按任务平均。用 21 类、72 个场景的合成记录验证过一类仅一题的情形，增加这题后按场景提高 1.39 点，按类别提高 4.76 点。
