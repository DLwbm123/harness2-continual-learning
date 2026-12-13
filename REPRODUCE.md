# 复核持续修订与专家适配

## 先看清分母

第 34 阶段和第 37 阶段测量未访问站点已有程序的数值，两个冻结程序共享一次站点选择。同一条流的重复查询相互关联。第 35–36 阶段只考虑可以区别“切换”和“保留”的决策子集，统计的是单站点选择。第 38 阶段考查读懂通告，不等同于程序数值正确率。不能把这三种准确率连成随时间进步的学习曲线。

## 先做离线核对

在项目根目录，用 Python 3.12 及仓库首页指定版本的上游依赖。第 37 阶段的 `replay.py` 读取已记录的原始选择和分数，顺序重建每个前缀，再调用旧程序计算新表。它会重算四个主要对照的配对区间，无需重新调用模型。复跑前确认该阶段的记录文件已在本地。

```bash
python phase37/replay.py
```

离线重放可以核对原选择如何转化为行为，不能据此验证底层模型在另一套硬件上生成相同分数。每一阶段对应的 README 给出事先指定的主比较。分支失败和事后诊断保留在相应的 RESULTS 中。

## 训练、重载和执行

原环境使用单卡 72 GB 显存、Python 3.12、PyTorch 2.8.0、Transformers 4.55.2、vLLM 0.10.2 和现成的 Qwen3-Coder-30B-A3B-Instruct-FP8 目录。权重路径为运行时当前目录中的 `weights`。不需要 OpenCode、付费服务或另起推理服务器。阶段 35–38 使用内嵌推理，原始模型保持只读，不将改动写回原权重目录。独立环境应使用版本兼容的 vLLM 引擎。实验代码读取该版本单进程执行器内部状态，并非任意引擎的通用接口。

在新的可写副本运行，以免覆盖旧记录。每条命令需在上一条正常退出后运行，第 35 和第 38 阶段不依赖彼此的增量。第 37 阶段固定使用第 36 阶段训练输出的 `delta.pt`。原服务器另有针对其目录、计时、挂载点和容量的控制程序。其他环境需按实际资源设置隔离、限时和容量守卫。

```bash
python phase35/experiment.py
python phase36/experiment.py
python phase37/experiment.py
python phase37/analyze.py
python phase38/experiment.py
python phase38/analyze.py
```

## 参数到底改在哪里

给定最后一个提示位置，策略保留原 FP8 主分支。前 47 层、最后一层的注意力、原路由和输出词表不更新。令第 48 层选中的专家编号为 e，路由系数为 w，专家激活为 z。每个专家的附加输出为 `w B_e A_e z`。对八个实际路由求和，添加到该位置原始 MLP 输出，再通过剩余残差、RMSNorm 与原始词表。z 在适配支路中从原 FP8 块及其缩放量重算。缓存只需要该位置的路由激活及原始输出和残差。每个样本的即时梯度经过已路由的矩阵，AdamW 的历史动量和权重衰减仍可能影响其他行。

全部 128 组秩 4 矩阵共 1,441,792 个参数。可更新参数总量、某个批次的激活专家数、峰值显存是不同概念。只适配末次决策位置使推理成本较低，也限制了能力范围。特别是在两个候选词之间选择时，这种增量可能近似一个在原生专家激活上的线性读出。和冻结模型比较只能说明改变决策的作用，不能独自证明稀疏专家优于共享参数、通用能力提高或开放式 agent 持续学习成立。

## 范围理解和真实通告归档

第 39 阶段的旧冻结列已按[勘误](phase39/RESULTS.md)修复，原始无效汇总单独留档。代码已按位置 0 代表 true 处理，重新运行时不应再次反转。第 40 阶段的学习目标是局部通告是否涵盖本站，最终评估则运行跨站点数值程序，同一条通告可能影响很多次选择。第 41 阶段以一条真实公开文档的摘要为输入。训练只用早期来源的 action 文本能给出的弱监督，预测任务为二分类。它只测一项归档操作，不能直接与阶段 40 的数值比较。

完成记录发布后，离线重放可使用以下命令。第 40 阶段依赖前述上游代码。第 41 阶段只用标准库。命令不需要原始文档或 GPU。

```bash
python phase40/analyze.py replay
python phase41/replay.py
```

对于需要重新采样的复现，在新副本中按以下顺序运行。归档数据的采样从公开 API 获取，应限制访问频率，遵守其使用规则。原始材料保留在受控目录中。比对生成的文号、日期与用途清单，如源站更新导致样本不同，须注明变动。第 41 阶段调用模型的目录中禁止存在 labels.json，真实类型在推理结束后才可交给计分器。下面代码在单机演示步骤，原实验中评分信息直到预测进程成功退出才传送到计算节点。用时限制以首次采集为起点。

```bash
set -e
umask 077
python phase39/experiment.py
python phase39/analyze.py
python phase40/experiment.py
python phase40/analyze.py
python phase41/collect.py runs/phase41
cp runs/phase41/inputs.json phase41/inputs.json
python phase41/experiment.py
test -s phase41/complete.json
cp runs/phase41/labels.json phase41/labels.json
python phase41/analyze.py
```

重新运行产生的统计量位于各阶段的 `export/`。重放命令使用 `recorded/` 中的原始实验记录，二者应分开保存。

## 随时间修订和多操作保持

阶段 42 从阶段 40 读取训练结束时的 `identified-1728.pt` 和 `templates.json`，完全不读取其测试预测。阶段 43 的数据采集使用阶段 41 在 `runs/phase41` 下的原始输入；只将学习期能辨认的信号用于第二个操作。它还需阶段 32、33、41 的文号清单以排除重合。完成记录发布后，离线重放分别使用以下命令，前者会重建决策历史和实际数值，后者核对记录的分组、保持和区间。

```bash
python phase42/analyze.py replay
python3 phase43/analyze.py replay
```

重新运行请使用新的受控目录，先按上节产生阶段 40 的学习增量。阶段 43 的时间限制从采集开始，数据库参考类型和日期字段的评分必须等所有训练和预测成功退出后才执行。

```bash
set -e
umask 077
python phase42/experiment.py
python phase42/analyze.py
python phase43/collect.py runs/phase43 runs/phase41
cp runs/phase43/inputs.json phase43/inputs.json
python phase43/experiment.py
test -s phase43/complete.json
cp runs/phase43/labels.json phase43/labels.json
python phase43/analyze.py
```

阶段 43 的历史状态按 float32 未压缩张量统计，含每个方向使用的所有 128 个专家位置。全量回放按保留的设计矩阵和目标统计。它们不等同于压缩后磁盘文件大小，也不能用来替代整个进程的显存峰值。比较组共享一次来源预填充。实际复核主方法时可移除全量回放对照及其缓存。

## 独立复验和固定字节预算

阶段 44 需要阶段 40 的已训练增量与模板。阶段 42 的源码用于推断，不依赖其测试记录。阶段 45 使用原始采集目录中第 41、43 阶段的摘要排重，沿用 43 的学习样本和提问方式。它不需要读取 43 的测试答案。下列第一组命令使用公开的已评分记录。第二组是独立复现，含新采集，须与原始运行目录隔离。

```bash
python phase44/analyze.py replay
python3 phase42/sensitivity.py
python3 phase45/analyze.py replay
```

```bash
set -e
umask 077
python phase44/experiment.py
python phase44/analyze.py
python phase45/check.py
python phase45/collect.py runs/phase45
cp runs/phase45/inputs.json phase45/inputs.json
python phase45/experiment.py
test -s phase45/complete.json
cp runs/phase45/labels.json phase45/labels.json
python phase45/analyze.py
```

其中 `check.py` 只依赖相同 Python 环境，使用 CPU 上的三块随机特征检查未压缩时的代数等价性。第 45 阶段的 `state.pt` 包含当前增量、按被选专家列压缩的历史矩阵及归一尺度。内存比较按算法状态张量计算，另报告序列化文件的实际字节数。运行期间会在显存里暂时重建完整矩阵。

## 重叠工作区和按指令选择模型参数

第 46 阶段不读取前轮测试输出，使用第 40 阶段的增量和模板，以及第 44 阶段的既有推断代码。每个独立流展开三条分支，前八轮共用。离线复核会重新运行范围推断和数值程序，可能需要约一分钟。第 47 阶段的离线重放使用原始问题划分和逐项预测，不需要 GPU。

```bash
python phase46/analyze.py replay
python3 phase47/analyze.py replay
```

第 47 阶段的新采集需已有第 41、43、45 阶段的临时输入目录和公开清单用于排重。两个固定的已训练控制组在第 43、45 阶段各自的 `state.pt` 中，需先从对应学习输入生成。只在新的隔离目录运行。第一次采集起使用同一六小时时钟。

```bash
set -e
umask 077
python phase46/experiment.py
python phase46/analyze.py
python phase47/collect.py runs/phase47
cp runs/phase47/inputs.json phase47/inputs.json
python phase47/experiment.py
test -s phase47/complete.json
cp runs/phase47/labels.json phase47/labels.json
python phase47/analyze.py
```

采集时各月数量由当时源站的可用记录决定。原运行的固定数量检查针对公开清单。若源站新增、撤回或更改记录，需要以同一文号清单取回对应材料并记录差异。不能将变动后的样本当作同一批。

## 操作目录和结构信用

第 48 阶段读取阶段 43、45 和 47 的原始保存参数及原始模型，操作目录和固定问题见 `phase48/experiment.py` 与 `phase48/questions.py`。工具选择顺序由固定随机源逐请求打乱。第 49 阶段仅复用阶段 40 的模板和增量。两项独立复核分别运行以下命令。

```bash
python3 phase48/analyze.py replay
python phase49/analyze.py replay
```

重新推理时，只给模型脚本传递输入文档。阶段 48 的评分器以已保存的每份判断重新计算报表并核对请求、路由和缓存。阶段 49 的离线复核重新计算结构信用及每个站点后验，验证两种强制端点和上一轮实现完全一致，再执行数值程序。

```bash
set -e
umask 077
python phase48/collect.py runs/phase48
cp runs/phase48/inputs.json phase48/inputs.json
python phase48/experiment.py
test -s phase48/complete.json
cp runs/phase48/labels.json phase48/labels.json
python phase48/analyze.py
python phase49/experiment.py
test -s phase49/complete.json
python phase49/analyze.py
```

请在新的隔离副本中执行上述命令，沿用原有时间和空间守卫。阶段 48 需第 47 阶段使用过的排重输入和清单，网络变动需要按公开文号核对。阶段 49 的输入完全由新随机域生成，语义模型只能访问本轮已到访站点的通告，未访问状态仅由事后的评分生成器使用。

## 正文路由和两次自由生成

阶段 50 与 51 使用阶段 47 的学习文档，按先前所有清单排重。公开重放只需 Python 标准库，不访问源站、模型、服务器或私有文件。

```bash
python3 phase50/analyze.py replay
python3 phase51/analyze.py replay
python3 audit/dependence.py 48 50
```

对于拥有相同权重和运行环境的独立副本，下列命令按先后顺序执行。阶段 50 需要第 45 和第 47 阶段的学习所得参数，阶段 51 还需要第 50 阶段保存的 `state.pt`。阶段 50 的主增量只由当前任务弱监督拟合。对照中使用旧的完整参数文件，但不读取旧评测决策表。阶段 51 用 3,385 份学习材料重建仅共享对照，各次自由调用和最终回答都没有词表限制。为避免漏传答案，采集目录与预测环境应相互隔离，模型只接收相应输入文件。沿用既有时间和容量保护。

```bash
set -e
umask 077
python phase50/check.py
python phase50/collect.py runs/phase50
cp runs/phase50/inputs.json runs/phase50/source.json phase50/
python phase50/experiment.py
test -s phase50/complete.json
cp runs/phase50/labels.json phase50/
python phase50/analyze.py
python phase51/collect.py runs/phase51
cp runs/phase51/inputs.json runs/phase51/source.json phase51/
python phase51/experiment.py
test -s phase51/complete.json
cp runs/phase51/labels.json phase51/
python phase51/analyze.py
```

`phase50/check.py` 在 CPU 上把隐式求解与双精度的显式设计矩阵比较，并检验了文档向量平移和打乱路由。实际推理还逐批验证输出请求顺序、同一正文的 token 边界和归一化的原生路由概率。阶段 51 的重放重新解析完整原生工具调用、检查别名和批次参数、复核每个工具的复用结果，重新计算交付数及学习前后的配对差。

## 工具入口与答复隔离

阶段 52 的新验证复用与第 51 阶段相同的三个历史参数文件，额外按照第 50 阶段的推导重建共享和正文均值两组。统一的旧问题和别名保存在逐请求记录中。以下复核只需要标准库。

```bash
python3 phase52/analyze.py replay
python3 phase52/trace.py
```

复核程序根据清单重建各次工具目录，分别解析多函数与单函数的原始输出，确认同一操作返回的判断逐项一致，再计算只能提交一项数字的严格结果。每个问题下的全部方法、阶段在同一个月组内，差中之差比较加入第三个操作时新旧交互流程各自的变化。说明和次序在同批次内固定，不同批次会改变。

从源站重建时需要前轮临时输入以排重，以及阶段 47 的训练用记录。推理与评分遵循此前的隔离和资源上限。

```bash
set -e
umask 077
python phase52/collect.py runs/phase52
cp runs/phase52/inputs.json runs/phase52/source.json phase52/
python phase52/experiment.py
test -s phase52/complete.json
cp runs/phase52/labels.json phase52/
python phase52/analyze.py
```

## 阶段 53、54 的修订诊断

在项目根目录用 Python 3.12 执行。只依赖标准库。阶段 53 和 54 使用全新模拟流。推理端输入生成和事后评价在同一公开代码库内，隔离依靠调用顺序。仅训练函数访问历史记录的目标。未把测试标签传给特征提取器或用于选择参数。重放程序从种子恢复分组、两版答案和所有配对区间。

```bash
python3 phase53/analyze.py replay
python3 phase54/evaluate.py replay
```

若需要从模型重算，请另建工作副本并按本文件前部说明准备环境。保留此前各阶段脚本，权重为同一只读本地 FP8 模型。执行下列一阶段命令需要遵守本机的资源要求。保持单卡，阶段之间不并行。生成器不依赖网络。程序会在对应阶段目录写入状态和输出。只有进程成功退出后才将两个输出移到该阶段的离线评分目录。分析会写入 recorded，故请在隔离的副本中操作。

```bash
set -e
umask 077
for n in 53 54
do
    mkdir -p "runs/phase$n"
    python "phase$n/experiment.py"
    cp "phase$n/complete.json" "phase$n/decisions.jsonl" "runs/phase$n/"
    if test "$n" = 53
    then
        python phase53/analyze.py
    else
        python phase54/evaluate.py
    fi
done
```

不同版本的底层内核、舍入和批次可能影响相近词元的排序。离线一致性仅验证保存的模型判断如何对应到报告中的结论。

## 第 55 阶段的外部规则转换

从根目录执行 `python3 phase55/measure.py replay`。一份通知的四个执行共享转换，脚本要求同一通知的原始生成一致，逐行解析，核对程序执行输出，再重算每个工作区的成对判断。有效性、语义恢复和最终记录判断是三个不同层次。

若需在独立工作副本重新计算，先以相同配置运行第 54 阶段，保留其 `state.pt` 中的 ordinary 向量。然后执行下列命令。

```bash
set -e
mkdir -p runs/phase55
python phase55/experiment.py
cp phase55/decisions.jsonl phase55/complete.json runs/phase55/
python3 phase55/measure.py
```

## 第 56 阶段的程序选择

用 `python3 phase56/evaluate.py replay` 在无 GPU 环境复核。模拟器公开生成原规则，执行端只加载当时的文字与两条历史回执。评分端用独立的四位真值表重建每个候选的结果，核对程序代号正确与九条记录全对是否等价。历史及评估通知以不同标识生成。抽象后相同的表达会复用，独立工作区的区间仅条件于登记的措辞；应另外看分措辞结果。

另行重算时先在数据准备侧运行 `python3 phase56/material.py`，只传其生成的 `runs/phase56/inputs.json` 至执行侧的 `phase56/`。该目录的运行组件是 experiment.py、policy.py 和 rules.py，需要前序的 phase53/core.py 及其依赖。在根目录运行 `python phase56/experiment.py`。成功退出后将 complete.json 和 decisions.jsonl 放在评分侧的 runs/phase56 目录，最后用 `python3 phase56/evaluate.py` 核对。运行组件不需导入材料生成器。

## 第 57 阶段的回执合并与动作对称

在项目根目录运行 `python3 phase57/measure.py replay`。本阶段区间以 16 个措辞为块。重新生成数据用 `python3 phase57/data57.py`。只传 inputs.json 及运行组件 normalize.py、experiment.py，按照第 56 阶段相同目录布局准备前置依赖。执行 `python phase57/experiment.py`，成功退出后把 decisions.jsonl 及 complete.json 移入评分侧 runs/phase57，再运行 `python3 phase57/measure.py`。

## 第 58 阶段的自然请求流

使用 Iñigo Casanueva、Tadas Temčinas、Daniela Gerz、Matthew Henderson、Ivan Vulić 等作者的 [BANKING77](https://huggingface.co/datasets/PolyAI/banking77) 官方训练集。作者的[研究](https://arxiv.org/abs/2003.04807)发表于 2020 年。数据依据 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。这里将原任务改为带模拟队列与延迟回执的版本化流。没有真实队列变更。原文不随本仓库发布。匿名下标以固定的 Parquet 行顺序为准。训练时只向模型和记忆提供历史片段、已有表和实际队列编号。运行结束后，评分端才把细粒度类别和开发下标加到输出中。

用 `python3 phase58/analysis58.py replay` 仅从数字选择复核，无需下载。其余步骤在独立副本中进行。安装了 PyArrow 的 Python 运行 `python3 phase58/prepare.py`，脚本固定训练分区与元数据的修订。只把 runs/phase58/inputs.json 传给计算侧 phase58。reference.json、原文分区和在线评分器留在准备侧。计算侧从项目根目录运行 `python phase58/experiment.py`，需要阶段 56 的 policy.py、rules.py 及其依赖。程序正常结束后，把 decisions.jsonl 和 complete.json 放回准备侧 runs/phase58。运行 `python3 phase58/analysis58.py` 生成可发布的匿名结果。请勿上传 runs 目录。

77 种语义使用单词元代码。每轮先计算整段的当时预测，再把该段回执写入内存。最终开发评估在冻结的历史库上用真实模型前向独立运行各组。模型推断语义，程序按当前规则表执行。即使意图错了也可能碰巧仍被两版表送入正确的队列，两种指标不能混用。

## 第 59 阶段的延迟写入

在根目录执行 `python3 phase59/measure.py replay`。复算沿用第 58 阶段的训练划分和输入文件。计算侧保留 phase58/inputs.json、catalog.py 及 memory.py，在同级 phase59 中准备 slow.py、stats.py 和 experiment.py。执行 `python phase59/experiment.py`。成功退出后把 decisions.jsonl 和 complete.json 复制到评分侧 runs/phase59，使用同一份第 58 阶段的 reference.json，执行 `python3 phase59/measure.py`。延迟组尚未写入时，late 和 written 均记为 −1。正式末测使用原生前向，对学习过程按反馈到达前的共享表示和分数估算。

## 第 60 阶段的撤回与改写

运行 `python3 phase60/measure.py replay` 检查匿名结果及每轮增删。重新执行需要阶段 58 输入和阶段 59 运行依赖，在计算侧新建无旧输出的 phase60 目录，放入 experiment.py 与 revision.py，在根目录执行 `python phase60/experiment.py`。历史冻结特征按块写入 block0.pt 至 block6.pt，不含开发请求或标签。保留在计算侧以便复用。仅在执行成功后将 decisions.jsonl、complete.json 传回评分侧 runs/phase60，并在该处复用阶段 58 的 reference.json。运行 `python3 phase60/measure.py`。各历史行的 edits 从自身所在阶段开始，逐项表示当时已接纳的伪标签或暂未接纳的 −1。

## 第 61 阶段的暂定判断与更正

在根目录执行 `python3 phase61/measure.py replay`。重算需保留第 60 阶段的 7 块历史缓存及第 58 阶段计算侧输入，执行 `python phase61/experiment.py`。结束后按前述方式把两个输出文件放在评分侧的 runs/phase61，使用阶段 58 的 reference.json，运行 `python3 phase61/measure.py`。每行 revisions 内层四列依序为全部重判、按领先第二名改写、按领先原判断改写、再要求有多版本区分证据。每一行从初见时起逐个时点记录，先核对原始反馈能否容纳各意图，再逐期复核变更、退回和当前活跃数。

## 第 62 阶段的专家选择

在根目录执行 `python3 phase62/measure.py replay`，核对候选得分排序、预算与真实决策。独立运行时仅需阶段 58 的输入数据，保留第 61 阶段的依赖，执行 `python phase62/experiment.py`。辅助重算对每个位置的八个专家按门控权重降序排列，对原始模型路由无改动。尺度文件只在计算侧。程序成功后将 decisions.jsonl 与 complete.json 放回评分侧 runs/phase62，依旧用阶段 58 的 reference.json，执行 `python3 phase62/measure.py`。scores 的每项按累计调用数、相对共享的下一批净胜数、累计改判数的顺序记录。

## 第 63 阶段的可区分分组

用 `python3 phase63/rank.py` 以精确有理数复核组数与秩，`python3 phase63/measure.py replay` 重算多时间点配对结果。计算侧依赖第 58 阶段输入和第 60 阶段七个历史块。执行 `python phase63/experiment.py`，成功后移动两个输出到评分侧 runs/phase63，使用阶段 58 的 reference.json，再运行 `python3 phase63/measure.py`。同一开发请求的 attempts 按时间排序，每一次记录均有以前后两张表评价的一次语义回答。分组条件是历史队列序列完全相同，矩阵秩没有用于算法选择。

## 第 64 阶段的长目录撤下与恢复

计算侧准备阶段 58 的 inputs.json、第 60 阶段七块历史缓存和阶段 64 的 transfer.py、experiment.py。执行 `python phase64/experiment.py`，成功后把两个运行输出放回评分侧 runs/phase64，使用第 58 阶段的 reference.json，执行 `python3 phase64/measure.py`。短历史特征保留在计算侧。无原始数据复核用 `python3 phase64/measure.py replay`。每个时点的 gap 表示短请求正式选择前两名的近似分差。两次请求的总量和计时在 usage 字段内，恢复时已包括短请求，不重复累加。表中时间为各次前向调用及其分词之和，不含调用之间的分差排序、离线评测和训练更新。对二次调用的分批差异、早晚时点与成本估计，可用 `python3 phase64/audit.py` 复核。

## 第 65 阶段的互斥意图组与返回顺序

先按第 58 阶段获得源训练分区。运行 `python3 phase65/order.py`（PyArrow）。仅传 `runs/phase65/inputs.json` 与 `phase65/{experiment,exposure}.py` 到模型端的第 65 阶段目录。使用前述模型环境和依赖、`phase64/control.py` 包装器及不超过六小时的剩余时间。只重用早期源代码，此次重新获取所有状态。成功退出后复制数字输出和成本到本地 `runs/phase65`，运行 `python3 phase65/measure.py` 和 `python3 phase65/measure.py replay`。单独复核公开结果只需第二条。分组与首版队列随机数种子相同，阶段 70 预先登记了独立重排。

## 第 66 阶段的成对辨别提示与回执修订

模型端沿用第 58 阶段的匿名历史输入和第 60 阶段历史缓存，使用 `phase66/{writer,experiment}.py`，从空的提示簿开始。第 64 阶段的包装器按 4 小时和 160 MB 预估配置。只在确认成功后取回 `decisions.jsonl` 和 `complete.json`。禁止传出可能复述原始文本的 `private.json`。离线在 `runs/phase66` 下沿用第 58 阶段的评分端 `reference.json`。执行 `python3 phase66/measure.py`，或只复核已发布记录时运行 `python3 phase66/measure.py replay`。评分器从数字候选对、回执和后续版本重建启停和修订次数，不能从数字记录恢复提示原文。

## 第 67 阶段的原生中间层表征干预

以第 58 阶段历史输入为唯一数据入口。模型端传 `phase67/{experiment,middle}.py`，复用第 64 阶段及此前的依赖。工作目录内保留原有的 `weights` 与分片索引。包装器使用四小时和 160 MB 预估。长、短历史在本次重新计算。中间层的附加投影和历史只需驻留内存。评分侧沿用第 58 阶段的 `reference.json`。退出后复制数字记录及成本到 `runs/phase67`，运行 `python3 phase67/measure.py`。只复核公开结果运行 `python3 phase67/measure.py replay`。

## 第 68 阶段的有限访问与历史重放

本地按阶段 58 的分区运行 `python3 phase68/material.py`。只传 `inputs.json` 和 `phase68/{experiment,acquire,geometry,scheme}.py`。从首次制作开始的六小时内，以第 64 阶段守卫和 250 MB 预估运行。需要阶段 60 的长历史及阶段 64 的短历史缓存。始终将这些共享前向列入来源成本，不能从重放的模拟调用数推断整个实验已经节省的实际时长。带有 PyTorch 的环境可运行 `python3 phase68/mathcheck.py` 和 `python3 phase68/visibility.py` 核对投影与访问限制。成功后取回数字记录到 `runs/phase68`，执行 `python3 phase68/measure.py`。只复核已发布结果时用 `python3 phase68/measure.py replay`，需要同仓库已发布的阶段 58 匿名记录。

## 第 69 阶段的第二语料双条件复核

本地在有 PyArrow 的解释器执行 `python3 phase69/multisource.py`。获取固定的 plus 训练和验证分区，额外的领域映射已写入 `multidata.py` 并附来源。按 `start` 记录的首次获取时间起八小时内运行。仅将构造的 `inputs.json` 和 `phase69/{experiment,multiview}.py` 传到模型侧，按 450 MB 与阶段 64 守卫设置。沿用旧代码，不用旧语料或旧拟合状态。评分端保留 `reference.json` 和原始分区。成功退出后只读取数字记录及成本，用 `python3 phase69/measure.py` 评分。公开记录可独立运行 `python3 phase69/measure.py replay`。

## 第 70 阶段的分组独立重排与准确率差估计

用公开阶段 58 数字记录，在准备侧运行 `python3 phase70/material.py`，只给运行侧发送构造的 `inputs.json` 和 `phase70/{sequence,experiment}.py`。复用阶段 60 的长请求缓存和阶段 65 的算法组件，重置全部拟合状态。以 150 MB 和 4 小时预算运行阶段 64 的守卫。返回两个数字文件后运行 `python3 phase70/measure.py` 或复核时 `python3 phase70/measure.py replay`，均依赖阶段 65 的匿名记录。`python3 phase70/check.py` 做条件期望恒等式验证，`python3 phase70/diagnose.py` 区分控制流不同选择的类型。

## 第 71 阶段的多轮字段状态与追问

获取 Google SGD 训练数据时需显式设置有效 HTTPS_PROXY，将 NO_PROXY 和 no_proxy 留空。执行 `python3 phase71/source.py`，按固定版本只读训练分区，生成 inputs.json 与独立 reference.json。服务器仅接收前者和 `phase71` 下的 `experiment.py`、`intervals.py`、`layout.py`，复用第 60 阶段及其依赖。不要把历史用户状态或开发未来回执加入输入。用 `python3 phase71/example.py` 可在合成例子上核验生存权重。运行结束后将 decisions.jsonl、complete.json 放到 runs/phase71，执行 `python3 phase71/measure.py`，或用 `python3 phase71/measure.py replay` 从数字记录独立复核。发布的数字衍生记录适用 [CC BY-SA 4.0](phase71/recorded/NOTICE.md)。

另可运行 `python3 phase71/diagnose.py`，用匿名记录检查旧回执的时间边界、首次出错方向和交付时点。若已在本地制备语料，追加 `with-input` 可排查短输入逐字重复。

## 第 75 阶段的批次重算

顺序先于 73、74 以及任何后续服务迁移检验。执行 `python3 phase75/make_inputs.py`，只传输 runs/phase75/inputs.json 及 `experiment.py`、`packing.py`、`design.py` 至对应工作目录。依赖第 58 阶段输入、第 60 阶段缓存、第 65、70 阶段和它们的依赖。第 70 阶段的 experiment.py 需保留在自己的目录，不能和本轮入口混合。原始张量仅在 GPU 进程内生效。将本轮匿名数字预测与计费文件置于 runs/phase75 后执行 `python3 phase75/measure.py`。已有公开数据可以直接 `python3 phase75/measure.py replay`，对照 65、70 的原始词元和重排。

## 第 73 阶段的两处干预

复用第 58 阶段投入的测试前开发请求、第 60 阶段的历史表示和相应实现。服务器工作目录只需本阶段的 experiment.py、restore.py 及 paths.py，以及原有依赖。长输入取得的主张量和十六层注意力仅在本轮进程持有。运行文件传回 runs/phase73 后用 `python3 phase73/measure.py` 以第 58 阶段对齐的 924 项精确意图评分。`python3 phase73/measure.py replay` 可从公开记录复核。

## 第 74 阶段的逐项写入检验

利用第 60、64 阶段历史缓存与第 68 阶段的访问接口，用 `python3 phase74/streams.py` 生成 12 组队列回执。只交付 inputs.json、experiment.py、learner.py、counterfactual.py、setup74.py，评分所用的精确意图保留在另一侧。可先用 `python3 phase74/verify.py` 检验联合二次型与重拟合、未查行权限。结束后把数字输出放在 runs/phase74，运行 `python3 phase74/measure.py` 或用 `python3 phase74/measure.py replay` 对照公开记录。这里对固定历史表示按可见性重放，不把相同结果当作全模型重新按到达批次执行。

## 第 76 阶段的按到达位置重算与词元级复核

先运行 `python3 phase76/spec76.py` 验证第 70 阶段的原方案失败且第 75 阶段的到达原精度版本合格。第 72 阶段旧协议没有执行。给模型侧送本次 inputs.json、experiment.py、decoder.py、spec76.py 及第 72 阶段的 config.py、evidence.py 和 scopes.py。需要第 58 阶段历史输入和既有实现。六小时与 230 MB 预估从生成输入起算。把完整退出的数字记录置于 runs/phase76，运行 `python3 phase76/assess.py`。仅复核时用 `python3 phase76/assess.py replay`，依赖阶段 70 和 75 的公开结果。

## 第 80 阶段的独立选择与真实回查

用 `python3 phase80/create80.py` 从阶段 64 和 69 的历史顺序生成各批回执。只传本次 inputs.json 和 experiment.py、online.py、credit.py、setup80.py，另并排放入第 77 阶段的 plan77.py、regret.py。第 77 阶段的模型和结果均不用。还要第 58、69 阶段的原有输入、68 和 74 阶段的求解代码及更早的模型依赖。准备至退出最多六小时，预估 280 MB。取回决策和计时文件后 `python3 phase80/assess.py`。已有公开结果用 `python3 phase80/assess.py replay`。

## 第 84 阶段的混合任务的读写归属

执行 `python3 phase84/material.py`，从第 58 阶段公开记录制备三种流。只交付 inputs.json、experiment.py、plan84.py、context84.py 和 memory84.py，模型端复用第 58 阶段的历史输入及第 76 阶段全部程序。首个任务时全部使用冻结代号，此后核对首个重排的整模型词元。各流训练的末端缓存只保留在模型端，不发到公开仓库。预计 2.1 GB，从制备起六小时。完整退出后用 `python3 phase84/assess.py` 或从匿名公开记录运行 `python3 phase84/assess.py replay`。

## 第 77 阶段的交叉拟合与下一批预算

用 experiment.py、plan77.py 和 regret.py，按原顺序读取第 58、69 阶段输入及第 60、64、69 阶段同一历史批次的缓存。训练时重建每个折的完整历史，不复用全量拟合的标签。运行上限六小时、预估 220 MB。完整退出后取回两个数字文件至 runs/phase77，运行 `python3 phase77/assess.py`。已有公开数据运行 `python3 phase77/assess.py replay`。

## 第 86 阶段的按前缀合并工作区

用 experiment.py、plan86.py、ablate.py 和 compile86.py 读取第 84 阶段的私有训练张量与原输入，不重新计算原历史，另外重跑三个首顺序做整模型核对。模型侧需保留第 84 阶段代码及其依赖。最多四小时，预估 180 MB。评分需第 84 阶段公开预测及第 58 阶段的匿名参考。完整退出后运行 `python3 phase86/assess.py`，需要从公开数字独立复核时用 `python3 phase86/assess.py replay`。复核包括从冻结代号和历史写入地址独立恢复前缀检验。

## 第 78 阶段的去掉结构化提示后的对话重放

用 experiment.py、clocks.py、spec78.py 及第 71 阶段的输入和依赖。追问位置仅用于独立的特权对照。六小时、预估 200 MB。取回数字记录后 `python3 phase78/assess.py`，复核已发布数据只需 `python3 phase78/assess.py replay` 和第 71 阶段匿名结果。由原语料衍生的记录适用 [CC BY-SA 4.0](phase78/recorded/NOTICE.md)。

## 第 87 阶段的自然领域与旧能力探针

只有第 86 阶段的先决条件成立才可执行 `python3 phase87/material87.py`。从第 69 阶段保留的原输入中抽出文字和目录，按公开记录制作回执，测试分区不参与。模型侧只交付本次 inputs.json、experiment.py、read87.py 和 case87.py，需要在位的 69、84 和 86 阶段代码与依赖。六小时从准备起算，预估 240 MB。成功退出后将两个数字文件放入 runs/phase87，运行 `python3 phase87/assess.py`。仅用公开数字复核时运行 `python3 phase87/assess.py replay`。

## 第 81 阶段的共享与隔离前缀

放置 experiment.py、cached81.py、schedule81.py，复用第 80 阶段的输入与依赖。vLLM 0.10.2 开启前缀缓存，核对每个请求的缓存盐策略、预填充请求号、后缀词元、位置和命中计数。重置后从同一空起点开始。四小时，预估 200 MB。运行结果置于 runs/phase81，执行 `python3 phase81/assess.py` 或仅从公开文件复核时运行 `python3 phase81/assess.py replay`。

## 第 90 阶段的小组接管和修订支持

用本阶段 experiment.py、rules90.py、transfer90.py 读取第 87 阶段的目录和训练流。不处理开发探针，不使用任何旧评分。重跑冻结模型，按同样的长期地址更新历史。需保留第 87 阶段依赖。六小时、预估 220 MB。结束后运行 `python3 phase90/assess.py` 评分，已有公开数据用 `python3 phase90/assess.py replay`，依赖第 87 阶段的匿名记录。

## 第 82 阶段的成对预测上层注意力

用 experiment.py、paths82.py、reduced.py 和 plan82.py，读取第 58 阶段历史和开发输入，需要第 64 阶段依赖。历史前向从头计算，只有第 32 块决策位置和其之前的位置统计进入估计器。内存中学习的映射不落盘。四小时，预估 130 MB。用 `python3 phase82/assess.py` 评分或 `python3 phase82/assess.py replay` 复核第 58 阶段匿名参考下的公开数据。

## 第 83 阶段的自由提取和调用值反馈

需保留第 71 阶段原训练分区的本地缓存及原有输入和参考。用 `python3 phase83/material.py` 在评分侧重建对话行对应关系，将不含逐轮用户状态及开发反馈的 inputs.json 与 experiment.py、backward.py、plan83.py 交付到模型端。复用第 66、71、78 阶段实现及其依赖。六小时，自制备开始计，预估 240 MB。生成的私有临时决策文件含原文位置，仅放入 runs/phase83。`python3 phase83/assess.py` 在本地按对话编号、去掉位置和所有文本，合并参考状态。`python3 phase83/assess.py replay` 只复核匿名数字。衍生记录按 [CC BY-SA 4.0](phase83/recorded/NOTICE.md) 提供。

## 第 85 阶段的预算分配与实际交付的分离

运行 `python3 phase85/material.py` 按训练历史重建八种反馈流。只把 inputs.json 与本轮的 experiment.py、plan85.py 传入，复用第 80 阶段代码及其依赖。各自独立查阅，只有在相同查阅路径且不影响参数时才共享不同答复政策的调用。六小时，从准备起计，预估 240 MB。模型端成功退出后 `python3 phase85/assess.py` 重新计算每个时点的门槛权重及真实选择。公开文件仅需 `python3 phase85/assess.py replay`。

## 第 88 阶段的批内隐藏切换

在本地用 `python3 phase88/material88.py` 生成只有前十四批回执的历史及四种用户次序。模型侧放本轮 inputs.json、experiment.py、plan88.py、switch88.py，沿用第 84 阶段的单组流张量及第 86 阶段程序。后七批的原张量不用于交付。另重跑全部整模型原始到达和第一个重排的四组核对。四小时，从准备起计，预估 180 MB。数字记录放回 runs/phase88，运行 `python3 phase88/assess.py`，公开数据复核可用 `python3 phase88/assess.py replay`，依赖第 86 阶段公开记录。

## 第 89 阶段的字段释义与同轮调整

把 experiment.py、temporary.py 和 design89.py 放在模型端，使用原第 71 阶段的输入及第 78 阶段代码和依赖。没有使用结构化追问标注。单卡最多四小时，预估 200 MB。成功退出后将数字记录置于 runs/phase89。运行 `python3 phase89/assess.py` 复核每次回查与交付，公开复核仅需 `python3 phase89/assess.py replay` 和先前的匿名参考。参见[数字记录许可](phase89/recorded/NOTICE.md)。

## 第 91 阶段的让跨版本证据解除修订保护

先执行 `python3 phase91/material.py`，使用现有第 69 阶段的训练输入和第 87 阶段的重排器。在本系列中设置 SERIES_DEADLINE 且第 79 阶段不能开始。只给运行侧本阶段的 inputs.json、experiment.py、plan91.py、admission.py。沿用第 90 阶段和更早的依赖。预估 190 MB、准备起两小时上限。`python3 phase91/check.py` 使用 CPU 张量检验不平衡计数和读出。成功退出后运行 `python3 phase91/assess.py`，公开数字直接运行 `python3 phase91/assess.py replay`。

## 第 92 阶段的把遗漏的值写回训练目标

保留服务器第 83 阶段历史输入与本次运行生成的私有决策位置，在模型端放置本阶段的 experiment.py 和 program92.py。沿用第 83 阶段实现依赖。只在交付历史一组后读取这组过去的提议和调用值。预估 130 MB，启动起至多 75 分钟。用 `python3 phase92/check.py` 验证合成例子。仅在完整退出后，评分端结合第 83 阶段位置与本地保留的参数和状态运行 `python3 phase92/assess.py`。私有结果含字符位置，不得公开。`python3 phase92/assess.py replay` 只需各阶段的匿名记录及代码。[衍生记录许可](phase92/recorded/NOTICE.md)。

## 第 93 阶段的隐藏切换与全局检查

准备端执行 `python3 phase93/material93.py`。使用第 88 阶段的历史与实现，部署顺序另外生成。给模型侧发送 inputs.json、experiment.py、policy93.py，保留第 88 阶段全部依赖。当前系列设置 SERIES_DEADLINE，并在官方测试前准备。单卡，自准备起至多一小时，预估 120 MB。CPU 上可用 `python3 phase93/check.py` 复核合成切换。成功退出后用 `python3 phase93/assess.py`，公开数字直接运行 `python3 phase93/assess.py replay`。 运行 `python3 phase93/details.py` 可从公开记录生成分组表。

## 第 79 阶段的独立留出验收

本阶段在第 93 阶段结束后执行，方法与判据在未读取官方测试前已由 [26c9f3b](https://github.com/DLwbm123/harness2-continual-learning/commit/26c9f3b98afbb0d759a9c6446db1aed6d8e757db) 和 [4947f2a](https://github.com/DLwbm123/harness2-continual-learning/commit/4947f2a1a051fc0f5dbd2d3452c5aff809a11719) 锁定。公开记录可只用 Python 标准库从项目根目录运行 `python3 phase79/assess.py replay` 和 `python3 phase79/tables.py` 核对所有判断、名单和分组表。不必重新获取测试文本。

完整复现需要第 77 阶段的依赖和训练分区的冻结表示。保留第 58、69 阶段的数据准备目录。在准备端设置 HTTPS_PROXY，令 NO_PROXY、no_proxy 为空。用有 PyArrow 的 Python 执行 `python3 phase79/holdout.py` 准备两套官方测试分区。仅将 inputs.json、experiment.py、confirm.py 和 plan79.py 发到运行端。reference.json 留在评分侧，测试材料不参与学习。从首次获取起计最多八小时，预计服务器新增 400 MB。所有运行成功退出后才将数字决策 decisions.jsonl 和计时文件 complete.json 放到准备端的 runs/phase79，与参考文件一起用 `python3 phase79/assess.py` 一次性合并。公开识别标签和预测均为去除原文后重新编号或重排的数字记录，见[来源和许可](BENCHMARKS.md)。

## 第 94、95 阶段的双向选择和一次性撤去长视图

两阶段[事先登记](https://github.com/DLwbm123/harness2-continual-learning/commit/c7ba885c984ec617569c232c8a138b93065a0763)及[冻结运行代码](https://github.com/DLwbm123/harness2-continual-learning/commit/14f16c44eba116d8fdd0b2c5af5077bde6791d1b)均在第 79 阶段评分前。两者只使用训练历史。第 79 阶段的任何文件都不作输入。公开复核依次执行 `python3 phase94/assess.py replay` 和 `python3 phase95/assess.py replay`，只需要 Python 标准库，依赖第 64、69、94 阶段的公开数字记录。分别运行 `python3 phase94/tables94.py 94` 和 `python3 phase94/tables94.py 95` 重建两组明细。带 PyTorch 的 CPU 环境用 `python3 phase94/check.py` 测试改变当前回执、全部拒绝、全部采用和两种日志的对应。

完整运行采用第 85 阶段的模型环境。第 94 阶段复用第 60、64 和 69 阶段在原始历史顺序保留的长短表示。准备端用 `python3 phase94/material94.py`，只给模型端传入当次 inputs.json、experiment.py、plan94.py、loop94.py。第 95 阶段沿用第 94 阶段的脚本依赖，改用第 58 和 69 阶段原始训练输入进行实际推理。此次规模按最初的系列截止时间确定。独立复现时用 `python3 phase94/material94.py 95 full` 产生四个种子，或用 `python3 phase94/material94.py 95 one` 产生一对，按第 95 阶段公开记录 cost.seeds 选相同规模。只传本阶段的 inputs.json 和 experiment.py，各自的计时上限为 45、60 分钟，预估各 200 MB。

每阶段完全退出后，分别将 decisions.jsonl 与 complete.json 从模型端放进对应的 runs/phaseNN 中。按编号先后用 `python3 phase94/assess.py` 和 `python3 phase95/assess.py` 评分。两阶段的每行依次为种子、批号、问题号、各个方法的记录以及可选的交叉部署记录。方法次序取自 plan94.py 的 ARMS 或 ACTIVE。每个基础记录含短代号、已查长代号、两个分差、选长标志和交付。真实推理的非首批另有两个解析代号。第 2 批起，使用延迟信息的方法还记录从上批分组撤去长材料的短预测，主方法多记录只保留采用项的短预测。

执行 `python3 audit/teaching.py` 可从第 94、95 阶段已经回放的数字记录区分未采用和答案不同，逐个去除来源组并核验首个得失样例。

## 第 96、97 阶段的提议与执行分开

两阶段[登记](https://github.com/DLwbm123/harness2-continual-learning/commit/7fafb823117a5d5d3415f0b1856a6b0c44bf0483)和[程序](https://github.com/DLwbm123/harness2-continual-learning/commit/f6e2877f9b40c628ccfc286ba2b3c9832fd42c70)在评分前固定。顺序运行 `python3 phase96/assess.py replay`、`python3 phase97/assess.py replay`，前者读取第 94 阶段的数字轨迹，后者从第 96 阶段公开数字中恢复两套名单。表格分别用 `python3 phase96/tables96.py 96` 和 `python3 phase96/tables96.py 97` 生成。合成数据上的 CPU 检验为 `python3 phase96/check96.py`。

先具备第 94、95 阶段的运行依赖。独立复现输入用 `python3 phase96/material96.py 96 replicate` 和 `python3 phase96/material96.py 97 replicate` 准备。参数 replicate 表示在原运行日期过后按既定种子另行重建，仍要设置各自的运行上限。第 96 阶段只传入本轮 inputs.json、experiment.py、plan96.py、transfer96.py。运行端按训练流读取第 94 阶段的 decisions.jsonl，并用同一份表示依次恢复三个历史。第 97 阶段再发自己的 inputs.json 和 experiment.py，只采用第 96 阶段 decisions.jsonl 中选中的位置，独立执行长短分支。两阶段上限分别为 20、25 分钟，预计各新增 160 MB。

两个输出文件的存放与前面相同。完整退出后在评分端用 `python3 phase96/assess.py` 和 `python3 phase97/assess.py` 合并评估。每一行依次是种子、批号、问题号、受教者自己的交付记录、分配时允许的短分差和变更信息、当批各提议的额外查询记录、上一批各提议的本批单用短预测。提议顺序为 plan96.py 中的 ARMS 或 MAIN。

运行 `python3 audit/selection.py` 从第 94、95 阶段的公开记录重建两套实际名单，分别固定分差、固定名额和按请求对齐抽样次序。该脚本不重新训练模型。

在第 94–97 阶段统计都存在时，安装 Matplotlib 和一种支持中文的字体，运行 `python3 audit/interventions.py` 可重绘四个阶段的配对差和区间。

## 第 100 阶段的材料一致与分歧

使用 `python3 phase100/assess.py replay` 和 `python3 phase100/tables100.py` 在第 94 阶段的公开轨迹上复核分组和全部端点。完整运行还需第 94 阶段的 inputs.json、decisions.jsonl 和原有长短冻结表示。向运行端发送本阶段的 experiment.py、ablate100.py 和 plan100.py，不生成新表或新请求。使用单卡控制器，预计额外 70 MB，自准备计最多 6 分钟。执行完成后将 decisions.jsonl、complete.json 放入 runs/phase100，执行 `python3 phase100/assess.py`。公开记录由种子、批号、原位置及 plan100.py 中六种写入条件的短预测组成。含 PyTorch 的 CPU 环境可运行 `python3 phase100/check100.py` 检查一次性干预同第 94 阶段的端点一致。

## 第 98、99 阶段的成对交换

[第 98 阶段](phase98/README.md)是根据第 94 阶段观察到的分配变化设计的训练流实验。只用训练分区，在新的重排上比较。用 `python3 phase98/assess.py replay` 重新计算每批的初始名单、各组成对比较、可交换名额和实际选择。若执行第 99 阶段，`python3 phase99/assess.py replay` 同时核对同序列两种实现的预测。各自明细用 `python3 phase98/tables98.py 98` 或 `python3 phase98/tables98.py 99` 重建。CPU 上可运行 `python3 phase98/check98.py` 核对合成反例的交换方向、三种运行规模及回放。

按第 94、95 阶段的环境准备。异日独立重建第 98 阶段时用 `python3 phase98/material98.py 98 replicate`。把当次 inputs.json、experiment.py、plan98.py、rebalance98.py 传给模型端。第 99 阶段若为两个分支，用 `python3 phase98/material98.py 99 pair`，三个分支时末尾改为 trio。第 99 阶段只发当次 inputs.json 和 experiment.py。上限分别为 15 和 20 分钟，预计服务器各新增不超过 190、140 MB。输入生成只依赖原历史及新排列表。

模型运行结束后按前几阶段存放两个输出文件。先后使用 `python3 phase98/assess.py` 与 `python3 phase99/assess.py` 离线评分。每行按种子、批号、问题号和各策略记录排列，次序以 cost.arms 为准。策略的前六个数值和第 94 阶段相同。若使用原生推理则非首批附上短视图和实际查阅的长视图解析代号。第 2 批起，估计延迟价值的策略还带四份上次各撤去一种材料后的短预测。成对法的每份只删同样多的长视图，整组方法删去的数量由原名单决定。

## 第 101–106 阶段的跨领域学习速度

先在数值记录上重算。Python 3.11 或更高、NumPy 2.2.3 即可，无需 PyTorch、模型、远程账号、训练文本或原始 Parquet。回放读取第 69 阶段的数值参考以及各阶段的压缩预测，按来源领域重建配对和区间。用相同的 NumPy 版本可以避免小数末尾差异。

```bash
python3 phase101/measure101.py replay
python3 phase102/measure102.py replay
python3 phase103/measure103.py replay
python3 phase104/measure104.py replay
python3 phase105/measure105.py replay
python3 phase106/measure106.py replay
```

用 `python3 phase101/tables101.py` 和 `python3 phase102/tables102.py` 重建前两张完整表。第 103、104 阶段分别用 `python3 phase103/tables103.py 103` 和 `python3 phase103/tables103.py 104`，第 105、106 阶段分别用 `python3 phase105/tables105.py` 和 `python3 phase106/tables106.py`。

### 重建 GPU 实验

操作前按[第 69 阶段](phase69/README.md)生成相同的训练与验证次序、两套原始表示及数值记录，确认领域清单对应同一版本的 150 个意图。这里所用第 69 阶段 inputs.json 中名为 test 的字段实际来自 **validation**，不是后来第 79 阶段的官方测试。模型端仍使用此前的单卡离线环境。所有结果、日志、临时文件和缓存均使用数据盘。使用独立的空目录复现，避免覆盖原记录。

各阶段的准备和评分均在模型进程之外。将下表中列出的文件从相应 phase 目录放入同一级的运行目录，路径布局须和前面使用的 phase 或 trial 系列一致。阶段间保留依赖程序和已完成的输出。制备端、评分端和录有目标的文件不交给学习器。每次只运行一个受保护的 experiment.py。使用第 64 阶段的进程树和存储保护，按实际环境更新计时和基线。具体数据划分、信号、判据、资源上限和停止条件见各阶段 README。

|阶段|制备端|运行端程序|依赖的输出|
|---|---|---|---|
|101|运行 phase101/material101.py|plan101.py、read101.py、experiment.py|本轮 inputs.json 和第 69 阶段的十四个 record 文件|
|102|运行 phase102/material102.py|plan102.py、live102.py、experiment.py|本轮 inputs.json、第 101 阶段的 probe.pt 和上行训练缓存|
|103|复用第 101 阶段输入|plan103.py、relation.py、experiment.py|第 101 阶段的输入、查阅决策及 probe.pt|
|104|运行 phase104/material104.py|plan104.py、calibrate.py、experiment.py|本轮 inputs.json 与第 101 阶段的 probe.pt|
|105|运行 phase105/material105.py|plan105.py、experiment.py|本轮 inputs.json、第 101 阶段 probe.pt 和第 104 阶段 names.pt|
|106|运行 phase106/material106.py|plan106.py、route.py、experiment.py|本轮 inputs.json、第 101 阶段 probe.pt 和第 104 阶段 names.pt|

模型端成功退出后，将 decisions.jsonl、complete.json 和存在的 series*.npz 放入对应的 runs/phase编号/。确认位于新的工作副本后，按顺序去掉上面命令中的 replay，生成对应的 recorded/。该步骤会写入本轮重算的公开数值记录。采用同一训练与评分环境仍可能因浮点舍入和实际批组产生小幅差异，不能把数值回放当作重新生成表示。

### 预测文件的轴

- 第 101、103、104 阶段每个种子一个 npz，pred 按轮转、检查点、分支、验证行排列。31 个检查点包括空历史和十个领域各三次学习。第 104 阶段末三个分支每个新领域都从相同空读出开始，其零反馈预测要取全局第 0 个检查点。
- 第 102 阶段每个 JSON 行为一个种子与一条轮转。每个领域的 p 为四个时点的原生及缓存两列，last 为流末联合复测的两列，chosen 仅用于核实查阅位置。末个领域不重复计为旧领域。第 105 阶段 pred 的轴依次为目标在环上的位置、历史领域数条件、预算、分支、验证行。
- 以上数字只含匿名位置和代号。语料许可见 [BENCHMARKS](BENCHMARKS.md)。旧任务变化按相同验证请求的前后配对计，按领域报告时采用等权，故不能直接从全体计数相减还原宏平均。

第 102 阶段另用 `python3 phase102/paired102.py` 计算用户级首次持续答对的描述性对照，`python3 phase102/figure.py` 生成实际代号的学习与复测图。制图使用 Matplotlib 和可用的中文字体。图中连续横轴为学完该领域至流末之间又学过的领域数。

第 106 阶段的 pred 仍是轮转、检查点、方法、验证位置。which 记录各个选择器选了第几个学习单元，首时点用 255 标记。active 记录各自使用当前局部读出时的预测。离线复核可以重建主方案及四个改变选择方式的对照。用 `python3 audit/task_curves.py` 从阶段汇总生成三档预算的紧凑 CSV，准确率与达标率采用 0 到 1 的比例尺度，变化有符号。overall_old_final_minus_initial 为每个设置的整体旧域变化，不能跨历史长度求和。最后四列为截断至 128 条的平均反馈量和对应达标率，仅有加密测量的第 108、109、111 阶段填写。空白表示未测量。

## 第 107–111 阶段的原生输出和达标时间

同样从项目根目录进行数值复核。独立执行每个命令，避免将前一阶段的模块搜索路径留给下一阶段。程序校验决策序列与已发布的 summary.json 一致，数值回放不需要 GPU。

```bash
python3 phase107/measure107.py replay
python3 phase108/measure108.py replay
python3 phase109/measure109.py replay
python3 phase110/measure110.py replay
python3 phase111/measure111.py replay
```

按同样的编号执行 `python3 phase107/tables107.py` 到 `python3 phase111/tables111.py` 重建表格。另用 `python3 audit/task_robustness.py` 重算先前领域数 1–3、3–9 的分段斜率和顺序敏感性。原生对照、达标时间图和三十次新抽样的复核图由 `python3 audit/task_figure.py` 从汇总和实际逐条记录重算，需 Matplotlib 和中文字体。汇总表使用 `python3 audit/task_curves.py`，等量历史的完整拆解见第 109 阶段专表。第 107 阶段顶层的 selection_verified 指是否像第 102 阶段那样与另一条旧轨迹逐点对照。本阶段的样本是新抽取的，查阅位置与本阶段规定名单的核对见 extra.queries_verified。

### 单卡重建

操作方法及受控目录要求同第 101–106 阶段。模型端依赖原第 69 阶段的训练短长表示、第 104 阶段生成的 names.pt 和此前各阶段相应源文件。每次使用新目录，先准备编号对应的输入，模型侧只读取该次 inputs.json 的无答案内容和所需的历史训练表示。模型程序均以各自的 experiment.py 为入口。按以下编号保留依赖文件。

|阶段|准备端|本阶段运行端文件|实际复用了什么|
|---|---|---|---|
|107|phase107/material107.py|plan107.py、window.py、native107.py、experiment.py|第 101、102、104 阶段的求解、原子保存和校准程序|
|108|phase108/material108.py|plan108.py、fit108.py、terminal.py、experiment.py|第 107 阶段的窗口和逐条读出安装|
|109|phase109/material109.py|plan109.py、experiment.py|第 105 阶段的历史组合和第 108 阶段的前缀学习与末层重算|
|110|phase110/material110.py|plan110.py、focus.py、experiment.py|第 107 阶段的窗口、第 108 阶段的末层重算|
|111|phase111/material111.py|plan111.py、experiment.py|第 107 阶段的窗口和第 108 阶段的 plan108.py、fit108.py、terminal.py 及其依赖|

第 107 阶段的 item 文件是每条完整流的就地恢复记录。先取回 decisions.jsonl、complete.json 和 series*.npz。若出现单独乘法与堆叠乘法的末位差异，按[补核步骤](phase107/recheck/README.md)在同卡读取原记录，并把补核产生的 complete.json 以 trace107.json 文件名一同放到 runs/phase107/。本次原始记录有 23 个位置需要补核。在另一环境重算时，若差异出现在新轮转，应相应检查实际涉及的轮转，不可直接复用其他运行的补核记录。第 108–111 阶段也仅将这三类文件送回对应的本地 runs 子目录，在新的工作副本中去掉 replay 生成新记录。任何阶段均不需要使用第 79 阶段的测试或答案。

### 记录解释

- 第 107 阶段的原生预测和配对矩阵预测沿用第 102 阶段的格式。series 文件包含全部问题上的 pred、各路由器选择的 which，以及当前本域读出的 active。除全量矩阵对照外，原生的 60 条抽样也按同一时刻、相同问题和实际读出核对。原生抽样和全量矩阵计分的分母不同。
- 第 108 阶段的 local、route 前三维为轮转、历史位置和反馈档。route 后两维为部署方式和验证行。固定写法没有先前校准，fixed 按原始环位置、反馈档、验证行保存。完整旧读出的预测从所在单元最后一档取得。末层投影使用相同的候选词元次序和模型归一化。
- 第 109 阶段的 local 与 old 前两维均为目标在环上的位置和历史种类。local 仅含收到新反馈后的十六个预算，old 含 0 条起点。old 的 255 表示启用目标领域读出，此时用对应 local 填入。真实对照只用相同的种类，交叉分析可将选择固定后替换写入系数的来源。
- 第 110 阶段完整记录各单元当前的 local 和全历史的 shared。两者都不含冷启动时点。route 记录无条件采用窗口时的选择，use 表示是否通过局部启用条件。旧读出仍取相应单元的第 128 条输出。三个时序排列与第 106 阶段使用同一生成函数。
- 第 111 阶段的 local 和 route 轴为轮转、历史位置、反馈档及验证行。编号 0–9 对应第 107 阶段旧抽样，10–39 对应新抽样。计分时需要同一仓库下的 phase107/recorded/decisions.jsonl 核实原生抽样，旧、新两组独立计分。summary.json 的顶层 arms、checks、criteria 只对应三十轮新抽样。replication 包含十轮原顺序的全量重算，matched 是原先每域六十行的重算，identity 是重算与当时实际代号的逐点一致数。
