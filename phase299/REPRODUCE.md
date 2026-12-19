# 复核与受控重跑

## 公开汇总

在本目录执行 `python3 -B report.py`。仅依赖 Python 标准库。脚本检查 26 组结果的配对差分、对错交叉表、共同起点风险、实际生成数量和退出状态，并重建核心表格。汇总不包含题目内容，因而不能据此重新评判单个答案。

## 数据边界

数据来自 [MedMemoryBench](https://github.com/AQ-MedAI/MedMemoryBench) 的[中文固定版本](https://huggingface.co/datasets/AQ-MedAI/MedMemoryBench/tree/df0e4892846b83123a401af5094337b3a9c5d9a0/data/zh)。按数据提供者条件使用。此次使用已准备的干净合成随访与日期和数值题清单。复测时将历史长度作为独立变量，分数不与官方全量评测直接比较。完整重跑需要同一份事先核验的本地题单和参考文件，仅下载公开原始数据无法保证得到完全相同的 76 题。

[输入模块](inputs.py) 从未公开的 locations.json 中读取两个目录字段 raw 和 prepared。

- raw 下的 READY 标记版本，clean.jsonl.gz 含按人、按时间排列的对话，questions.jsonl.gz 为去答案题面，仅保留 persona_id、query_id、query_type、question、session_id 五列。每行由 persona_id 起始。按原始顺序，从 101 次记录中只索引前 100 次，按角色切为最长 222 字符、步长 186 的片段。BM25 文档频率和平均长度仅用截止时点前的本人记录。各分支共享检回片段。
- prepared 下的 train、dev 各有 questions.jsonl 和 candidates.jsonl。前者提供 key、question，后者提供 key、group、original。固定事实的分组为 early 或 past，其余为更新题。key 连接患者序号和原始题目编号。排除训练区评测清单 104 题及同题干后抽取 80 个无答案问题，其中 64 个拟合、16 个估值。训练与评测患者的重叠仅限于旧题。开发区两位患者全部排除在学习之外。
- prepared/private 下的 train、dev 各自保管 references.jsonl。计分读取 key、parsed 的 kind、value、unit，以及 evidence 中的 visit。源就诊位置仅用于评分后的检索诊断。未用来源或答案生成建议、选择方向、调整提示或选择轮次。开发题单事先经过可评分性核验，故无 GT 指学习和推理阶段，不涵盖题单构建与事后评测。

## 运行环境及顺序

1. 使用隔离的 Linux 工作目录，在数据卷上预置 state、只读 weights 与本地 env.sh。weights 是 Qwen3-Coder-30B-A3B-Instruct-FP8，env.sh 选择带 PyTorch、NumPy 和 vLLM 0.10.2 的离线环境。[推理引擎](engine.py) 使用该版本的内部接口，令牌上限 8192，关闭多进程，启用贪心解码。单卡编号 7，须通过设备 UUID、显存和挂载点检查。应用目录应为空白新目录，避免复用旧输出。不同硬件或调度批次可能改变浮点结果。
2. 将本目录的运行源码置于工作根的 trial299。把 [learn.py](../phase298/learn.py)、[consolidate.py](../phase297/consolidate.py)、[fit.py](../phase262/fit.py)、[schedule.py](../phase125/schedule.py) 一同置入 trial299，另将 [control.py](../phase64/control.py) 放入工作根的 trial64。准备上述只读输入和私有位置配置。数据、密钥和机器环境均不随仓库分发。
3. 从工作根执行 `python3 -B trial299/run_stage.py 0`。在 [启动入口](run_stage.py)、[离线设置](start.sh) 和[资源检查](guard.py) 下运行[四阶段实验](experiment.py)。保留单次六小时截止、目录与工作根增量各 40 GB 的保护阈值，剩余空间底线为 250 GB。训练时，[经验生成](collect.py) 对同一前缀比较有无本例建议的预测，最多取四个低置信度位置。分支间不传递评测答案。
4. 待退出文件为零且完成标记有效后，再单独运行 `python3 -B trial299/scoring.py` 与 `python3 -B trial299/audit.py`。评分程序先核验所有题目键，再读取参考答案。默认按日期、数值、区间精确匹配，双方都有单位时须一致，另报单位严格相同口径。首轮结果不重试纠错。计分输出保留在受控目录。审计程序只汇总对错模式和差异类别，不回流到学习。
5. 本次发布的 recorded 分别保存评分输出中的 summary、training、resources 与审计输出 audit。剔除各组的 people 及各次尝试的 end 时间戳，仅保留匿名汇总。summary 的 b、m、f 对应基座、第二和第四阶段，early、late、new 对应 40 次、100 次及新患者原始提问时点。复用完全相同输入与读出的 92 个结果，实际模型回答 976 次。

本实验仅用于方法研究。原始病史、题单、逐题预测、参考答案、患者级统计、特征和权重均不公开。
