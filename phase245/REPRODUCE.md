# 复算两项多轮任务

所有路径相对于仓库根目录。正式协议在 [LOCK.md](LOCK.md)，训练侧修正在 [DEVELOPMENT.md](DEVELOPMENT.md) 和 [RESPONSE.md](RESPONSE.md)。开发分数和正式分数分别存放。编号是作业代号，不能当成随机种子。

## 只复核公开结果

用 Python 3.12 运行 `python phase245/retention.py`。只读匿名场景成功标志，检查终点平均通过率与遗忘值，输出从起点到首任务、从首任务到终点、在第二任务上更新前后各有多少题由对变错和由错变对。首任务起点对参数分支用未训练门控 O，检索分支用无检索的 direct。最后一列假定恰好救回所有旧题的对转错，其他结果一律不变。假设只用于描述该批样本上靠挽回退步所能贡献的分数，没有约束改正一直做错的题或学会新题的空间。

`recorded/formal.json` 中每个 `by_group` 的列表依次对应 A、B 和可用时的 C。A、B 的第 i 个元素来自同一原场景，C 独立。前缀 0 表示 A→B，1 表示 B→A。`first` 为第一阶段快照。`success` 是完整任务判分，`strict_success` 额外检查参考操作为空时没有调用。按两个顺序各 50 个旧任务和 50 个后学任务加总即可复算终点，区间应按 50 个场景联合重抽。两个顺序不增加独立场景数。

## 重新运行

1. 在新的私有目录按[开发说明](README.md)准备 Python 3.12、NumPy 及模拟器依赖。在仓库根运行 `python phase245/bundle.py`，从公开 wheel 生成分区、模拟器及公用运行依赖。只把 `runs/phase245/pilot_only` 内的公用依赖交给单卡工作目录。正式运行仅需其下的 trial35、trial64 和 trial245 中的公用模块、模拟器、guard.py 和 start.sh。不要传输本地上级目录、private.json、评分程序和参考操作。保持脚本内的断言开启。
2. GPU 工作目录应事先配置离线 Qwen3-Coder-30B-A3B-Instruct-FP8、兼容的 vLLM 0.10.2 和 CUDA 环境。按开发说明准备好环境、锁文件所在目录、挂载、起始用量和共用时限。推理使用进程内引擎。单条门控预填充关闭前缀缓存，动作生成按批处理，每个进程仅复用完全相同的请求。相同随机种子不能保证不同硬件、批次或内核下的逐 token 一致性。
3. `programs.json` 列出各作业的源文件和配置。逐个在本地运行 `python phase245/staging.py N`，只把新生成的 `runs/phase245/outgoing/trialN` 交给工作目录。代入实际编号 N。前一个作业成功退出且资源充足才运行下一个。在工作目录执行 `bash trial245/start.sh N`，把标准输出与错误输出保存在对应 trialN 的 run1.log。开发编号为 252、254、255。252 保留了已知的跨批次判别偏差，只用于追溯开发过程。复算正式结果可直接依次运行 256、257、258。
4. 256 仅接收两批训练对话，产生两方向学生状态和私有策略库。257 用冻结参数评测，258 分开评测两种外部检索。两个评测进程只读训练产物，不交换测试输出。每个作业成功退出后，将 exit1、budget.json、storage.jsonl、run1.log、complete.json 取回到本地 `runs/phase245/N`。评测作业还要取回 complete.json 的 keys 中每个名字对应的 JSON 文件。模型、训练记录和预测留在私有目录。
5. 两个正式预测作业都完成后，本地运行 `python phase245/grade.py`。先核对 [assessment.json](assessment.json) 的全部分支、轨迹数量、每条记录的轮数和调用标记，再读取正式参考，检查参考轨迹本身能通过，最后按场景配对评分。用受限字面量调用替换原评测器的动态执行，保留状态和返回检查。本地开发评分使用 `grade.evaluate([255], True, ['P','D','Z','SD','R','U','H','T','V'], [], Path('phase245/recorded/check.json'))`。完整运行记录可用 `python phase245/checks.py` 汇总，该脚本还需要三个开发作业的摘要。
6. `recorded/checks.json` 中的 generated 只计实际生成次数，requested 包含完全相同的请求复用。prefills 与 probe_tokens 另计特征和判别前向。训练阶段同时做了两次额外尝试来构建 RC，无法将合并耗时当作某个单独方法的训练成本。
7. 额外的[失误排查](DIAGNOSIS.md)与主检验分开。计数脚本 `actions.py` 在开发和正式的匿名成绩均生成后运行，只做离线操作对齐，既不采样也不重新调用评测器。old_veto_loss 表示原先通过的旧题在完全相同的实际调用前缀后，第一次操作差异发生在要求行动而终点门控禁止的轮次。训练侧 `feedback.py` 由 256 的 bundle 和探针在 CPU 复算，仅在产生这些文件的私有工作目录中运行，将标准输出的汇总 JSON 记为 `recorded/feedback.json`。不把训练记录或探针发布到仓库。
8. 在本地运行 `python phase245/retrieval_analysis.py`，仅用已发布的正式匿名结果重算外部记忆配对区间。early 表示在目标任务到达之前，只能检索另一项的记忆。该分析不触及原始输入和参考。
