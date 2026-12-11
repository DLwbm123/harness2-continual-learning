# Harness² 持续学习实验

本仓库记录冻结本地语言模型后，agent 在一道任务中产生的 harness 修改能否在后续任务中复用。实验建立在 Google Research 的 [Harness²](https://github.com/google-research/harness2/tree/6868817518876de8fd170c6a8354daca273b6191) 上。

## 第一阶段 · 新账本上的直接复用

基础脚本漏算负数。第一题的 DOM 候选修复了求和逻辑，但最终采用的 harness 与基础版本相同，经验库也为空。我们冻结第一题的快照，在六本新账上分别执行三个条件。每个条件与账本组合运行一次，没有候选生成或测试时修改。模型看不到事后计算的标准值，未交付答案计为失败。

| 条件 | 答对 | 未交付 |
| --- | ---: | ---: |
| 原始 harness | 1/6 | 1 |
| 第一题自然继承的状态 | 0/6 | 3 |
| 直接载入第一题修正后的 DOM harness | 5/6 | 1 |

直接复用组的五次正确交付都有调用修正脚本的记录。另一题的执行器没有完成工具调用。事后单独重放脚本得到 6/6。自然继承组和原始组具有相同的初始状态，分别采样执行。这六个合成例子支持同类任务上的直接复用，尚未验证系统能自动积累修正或长期保持能力。

[逐题结果](phase1/recorded/scores.json) · [脚本重放结果](phase1/recorded/helper_replay.json) · [运行协议](phase1/recorded/protocol.json) · [冻结的 harness](phase1/harnesses)

## 不用 GPU 验证求和脚本

从仓库根目录运行以下命令，可以用 Python 标准库重放六本账并核对保存的结果。

```bash
python3 phase1/replay.py
```

## 复跑本地模型实验

原实验使用 Qwen3-Coder-30B-A3B-Instruct-FP8、vLLM 0.10.2、OpenCode 1.14.18 和一张 72 GB GPU。公开运行器直接载入保存的快照。下面的步骤从这六本账起跑。

1. 使用 Python 3.12 或 3.13，安装上面链接指向的 Harness² 提交。已有该版本本地检出时，可运行 `python -m pip install -e /path/to/harness2`。将 OpenCode 的 `opencode` 可执行文件加入 PATH。
2. 为本地权重启动支持工具调用的服务。运行前将 `MODEL_DIR` 指向权重目录。服务地址、模型别名和 24 步会话上限对应 [agent.json](phase1/agent.json)。
3. 指定一个尚未创建的输出目录，再运行评测。18 个独立会话完成后，运行器根据答案文件和工具事件生成新的 `scores.json`。模型采样可能导致结果波动。

```bash
vllm serve "$MODEL_DIR" --served-model-name worker --host 127.0.0.1 --port 18741 \
  --max-model-len 65536 --max-num-seqs 1 --gpu-memory-utilization 0.80 \
  --enforce-eager --enable-auto-tool-choice --tool-call-parser qwen3_coder
# 在另一个终端运行
python phase1/evaluate.py runs/reproduction-01
```

发布的逐题数据保留了答案、参考值、脚本调用和交付状态。命令中的工作目录已改为相对路径。评分忽略 OpenCode 初始化工作区时创建的依赖文件。上游衍生的示例与模板沿用 [Apache 2.0 许可](UPSTREAM-LICENSE)。

## 第二阶段 · 自动采纳与复用

固定第一题真实产生的同一候选池，在三对独立决策中比较原 Composer 与程序化安装。选择器一次自主选中并保存了修正后的 DOM，下一题确实调用了该版本。原 Composer 三次均保留了基础状态。[第二阶段实验、诊断与逐次记录](phase2/README.md)

## 第三阶段 · 连续更新与旧能力保持

24 条序列和 288 次完整 agent 执行已完成。作用域组在程序主指标上低于整体重写和直接采用原始条件；逐次记录定位到修复接口与当前请求覆盖两处问题。[完整结果与诊断](phase3/RESULTS.md)

## 第四阶段 · 新措辞与修复对照

修复相对相同门禁提高 4.86 个百分点，仍落后于整体重写。预定义的新旧任务冲突样本数为零。[完整结果与机制诊断](phase4/RESULTS.md)

## 第五阶段 · 持久动作库的调用

固定动作库，语义选择、词相似度和字面规则在新措辞上的最终程序准确率分别为 57.29%、42.71% 和 22.22%。[完整结果与逐题记录](phase5/RESULTS.md)

## 第六阶段 · 完整 agent 的可审计交付

语义选择和词相似度分别实现 17/96 和 7/96 次可审计正确交付，成功调用程序分别为 24/96 和 23/96 次。[结果与执行链审计](phase6/RESULTS.md)

## 第七阶段 · 无标签动作修订

区分性探针的最终准确率为 63.54%，随机探针为 59.90%，差值区间跨零；仅描述组全部回退到原动作。[结果与候选选择记录](phase7/RESULTS.md)

## 第八阶段 · 模型预测行为变化

83 次约束动作选择均返回同一字母。自适应方向筛选只保留了 80 个原本包含精确目标的候选池中的 11 个，动作习得主指标未改善。[完整结果与事后审计](phase8/RESULTS.md)

## 第九阶段 · 选择接口校准

单字符动作选择在简单题上换序前后均答对 20/20。方向任务两种接口均未达到冻结门槛。[完整结果与回复](phase9/RESULTS.md)
