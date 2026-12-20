# 复核与运行

## 仅用公开结果核算

在本目录使用 Python 3.12 执行 `python3 -B analyze.py`。输入为 recorded/summary.json 与前两次公开的匿名计数，输出为 recorded/comparison.json。沿用[原版统计程序](../phase303/report.py)进行相同实例、顺序和流程族的配对比较。附加对照来自 [30B 四组](../phase303/README.md)和 [32B 单独执行](../phase304/README.md)。上次单独运行的起点仅作参照，不替代本轮同时执行的不更新组。

## 在离线环境执行

1. 需要已授权的 EvoTrace v1 环境和九族原始数据，参见[准备步骤](../phase303/REPRODUCE.md)和[32B 运行说明](../phase304/REPRODUCE.md)。运行根目录保留 trial302/assets 的只读编码器、trial303 的输入和最终修正后的控制器及运行代码、trial304 的 policy.py 和已有 AWQ 分片链接。复用同一离线环境、GPU4 和工作根目录的互斥锁。不要准备旧的学习状态、答案轨迹或记忆副本作为新输入。
2. 新建空的 trial305，创建时立刻在 origin 写入 Unix 秒。放入 stage.py 与 PLAN.md。工作根目录执行 `python3 -B trial305/stage.py`。脚本用链接引用数据、作者代码和只读权重，按[九族运行程序](../phase303/experiment.py)生成独立入口，唯一的求解策略变化为载入[32B 策略类](../phase304/policy.py)。每个进程只向自己的新目录写入实验记录。
3. 在工作根目录执行 `python3 -B trial305/run_stage.py 0`。守护程序在启动前核对独立磁盘挂载和显存余量，按原始时钟硬超时，同时检查工作目录增量与本次目录实际占用。日志为 runN.log，退出码为 exitN。只有上次进程确实失败且已修复技术原因才可按原时钟重用入口。由 record/resume.json.gz 恢复已完成的评测块与学习批次，未完成批次会重算。
4. 结束后运行 `python3 -B PATH_TO_PHASE303/export.py trial305`。仅导出通过核验的匿名计数到本地 recorded/summary.json，执行本页首项核算。不能将私有对话、手册、参考工具参数、模型文件和上游材料随结果发布。

运行时复用 Python 3.12、PyTorch 2.8、vLLM 0.10.2 和 Transformers 4.55.2。推理引擎预留 9 GiB 的 KV 缓存，同时调度至多 16 个序列。按模型原生的 Hermes 标签读取工具调用。提示、每题工具与轮次上限、学习回调和 JSON 重试规则见[冻结方案](PLAN.md)。学习回合均是 32B 现场生成，回放评分在控制器更新后执行，学习模块不接收验证器结果。
