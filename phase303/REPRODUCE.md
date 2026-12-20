# 分层对照复核说明

## 数据和执行端

1. 使用 [公开 v1 发布包](https://anonymous.4open.science/r/EvoTrace-20271) 及其 LICENSE。按原路径提供 data/ae_sop/v1 的 families.jsonl、manifest.json、reference_atoms.jsonl、tool_specs.jsonl，及 cohort.choose 选出的九族 acquisition.jsonl.gz 和 test.jsonl.gz。stage.py 只复制运行所需的环境、回放、评测和方法模块。源码中的包名为 evobench。来自作者的控制器与模拟器按原样放在私有运行目录，未将其重新发布。
2. 使用 Python 3.12、PyTorch 2.8、Transformers 4.55、vLLM 0.10.2。复用数据盘根目录既有的 env.sh、state、只读 weights 和 trial302/assets，分别提供离线运行环境、互斥锁、Qwen3-Coder-30B-A3B-Instruct-FP8 与 Qwen3-Embedding-8B。编码器版本见 [model.py](model.py)。单张物理 GPU 4。编码请求后释放编码器显存，再启动求解模型。每条请求单独编码，只有已完成的同族学习题可进入检索索引。
3. 保存仓库相对目录结构。在准备开始时向空的运行目录 trial303/origin 写入 Unix 秒。执行 `python3 -B stage.py RELEASE_ROOT RUNTIME`，RUNTIME 为该新目录。脚本继承之前的资源守护，配置原始时限、目录阈值和缓存位置。在工作根目录执行 `python3 -B trial303/run_stage.py 0`。重试仍使用同一目录、原始时间和已确认的检查点。
4. 每个顺序各生成 180 个无学习测试回合。之后分别在 25%、50%、75%、100% 评测。不同流程族和方法可合批，同一方法在同一流程族上按顺序逐题更新。评测不写入学习状态。每个更新批次和每个评测块后将各控制器状态落到 record/resume.json.gz。发生故障时未完成的批次从上一个完整恢复点重算。原始可见对话、回放、控制器状态保留在私有环境。

## 结果复核

- 完成后在工作根目录执行 `python3 -B PATH_TO_EXPORT/export.py trial303`。核对每题的归属、适用要求、正确要求、工具次数和停止原因，逐一比较原版报告。只将输出的匿名 JSON 存入本目录 recorded/summary.json。
- 在本目录执行 `python3 -B report.py`，从匿名结果重算 recorded/comparison.json。总计 45 道独立测试题，三个顺序共享这批题。配对比较按同一顺序、同一流程族和原始实例标识。FSR 为全部适用条件都满足的比例，逐题 AMR 给每道题相同权重，pooled 与公开代码一样合并要求。report.py 中百分比和百分点均按 0–100 表示。
- 参考口径取自 *EvoTrace: Benchmarking Self-Evolving Agents on Procedural Tasks through Experience-to-Behavior Tracing* 表 3、表 14 及图 30、图 31。表 3 的增益为各自相对起点的变化，不等同于终点相减。报告还提供终点减 Baseline 和扣除 Baseline 自身波动后的变化。文献的全量数字只作描述性参照，不能据此声称统计等效。
- 论文用的是作者自有求解器和用户模拟器。这里使用 [公开控制器](https://anonymous.4open.science/r/EvoTrace-20271/evobench/methods) 和本地的 [执行逻辑](actor.py) 与 [学习回调](methods.py)。没有使用作者包装器从 verifier 推导的奖励。所有结构化学习输出先生成，再通过原控制器更新，最后才回放打分。自评和更新的输入中不含评分、参考调用或测试反馈。具体取舍见 [冻结方案](PLAN.md)。

## 运行中的格式故障

顺序 11 完成 25% 评测后，ACE 反思回调在下一学习批次执行了原定两次解码，仍未产生可解析且字段完整的 JSON，进程按约定报错退出。首轮日志没有保留出错的原始响应，不能区分截断与字段错误。修复仅约束反思格式错误后的那一次重试，保持初次调用、模型、提示、重试次数和总词元上限不变。重试时让模型输出紧凑 JSON，反思限 320 个可打印英文字符，不含双引号和反斜线。标签只允许当前手册已有条目编号和规定枚举，数量上限为已有条目数，允许空标签列表。失败仍报错，不伪造评判或跳过更新。使用模拟手册验证了 0、1、6、10、38 条规则的格式约束。恢复点包含全部 132 个已完成学习回合和 72 份评测，保留原有结果。模型调用统计只计已完成和成功恢复的回合，失败批次的额外成本计入总历时。
