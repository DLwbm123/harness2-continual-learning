# 复算与复跑

## 用公开汇总复算

在本目录用 Python 3.12 运行 `python -B report.py`。脚本仅用标准库，核对每组题数、拆分后正确数、第四组复用、旧组正反向变动、筛选量和方法间差值。输出工具名及参数值正确个数，分母见 [summary.json](recorded/summary.json) 各项的 tools、args。原始题目及生成文本不在发布范围，公开汇总可检验算术和方法间配对计数，无法重建每个请求。

## 重新生成

1. 在独立的评分目录的 `data/` 下准备 [ToolACE 的 data.json](https://huggingface.co/datasets/Team-ACE/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734) 和[作者的八个 subset 文件](https://github.com/Wuzheng02/Agent-Dice/tree/32c0164f945f242a036b6f6876d0e406995cc90e/Data/tooluse_data/split_subsets)，原文件名不变。用 `python -B prepare.py <评分目录>` 按 [预设协议](PLAN.md) 构建输入、训练区反馈和抽样统计。评分端保管原始数据和反馈文件。仅先发送 inputs.json。
2. 离线计算环境为 Linux、Python 3.12、PyTorch 2.8.0、vLLM 0.10.2、Transformers 4.55.2、tokenizers 0.21.4、NumPy 2.2.6，单张 RTX PRO 5000 72GB。使用 vLLM V1、单进程 eager、BF16 计算和已有 FP8 权重，单批不超过 24 个并发请求和 8,192 个词元，窗口 8,192。用 [device.py](device.py) 检查型号、物理设备绑定及引擎设置。vLLM 内部的 logits_processor 钩子与该版本有关。
3. 用独立工作根目录和未用过的 trial298 子目录。工作根下有 `weights/`（Qwen3-Coder-30B-A3B-Instruct-FP8，含模型说明）、`env.sh`（设置本地 Python 环境和离线缓存）、`state/` 和 [trial64/control.py](../phase64/control.py)。示例启动器针对既有单卡设备 7 和数据盘，换机器时要同步核对挂载点、设备号和剩余容量保护。将本目录的 Python 文件、start.sh、inputs.json 放到 trial298，另复制[联合估值](../phase125/schedule.py)、[岭回归](../phase262/fit.py)、[两步试更新与排序](../phase297/consolidate.py) 三个模块到同一子目录。所有目录都留在同一数据盘。
4. 从工作根执行 `python -B trial298/run_stage.py 0` 测初始状态、生成训练轨迹和无参考特征。确认退出码为 0 和 output/done0.json，再执行 `python -B trial298/run_stage.py 1`。再次确认正常退出和 done1.json 后，才放入 feedback.json，执行 `python -B trial298/run_stage.py 2`。三个阶段共享原始时限和保守空间限制。该启动脚本整理了本次使用的分段启动命令。实际运行的首次尝试在保存第一批初始预测后记录日志时退出，已修复参数名冲突，后续直接复用第一批。未重抽样或刷新时限。
5. 离线评分端建立 `received/`，放入 record 下的 base、useq、uslow、ufast、ujoint、gseq、gslow 开头的各批次 JSON 和 output 下的 step 文件。不要合并训练建议或反馈。用 `python -B score.py <评分目录>` 得到预定主结果。另将资源使用摘要保存为 received/telemetry.json（只供转存，不参加打分），用 `python -B audit.py <评分目录> <新结果目录>` 生成各项汇总。评分端 NumPy 2.2.3。
6. [score.py](score.py) 兼容含空格的函数名、多次调用、嵌套的列表和字典。对无法解析的值保留原始字符串。参考本身不是可解析调用列表时，按事前方案回退到去首尾空格的原文匹配。它会漏掉语义等价的自然语言答复。另报 [作者公开实现](https://github.com/Wuzheng02/Agent-Dice/blob/32c0164f945f242a036b6f6876d0e406995cc90e/Code/test_loop_tooluse.py) 的工具和参数命中口径。后者用简化正则建表，重复的工具和同名字段会合并，也不会单独惩罚额外调用。
7. [audit.py](audit.py) 中按参考形式拆分和错误归类是看到覆盖率后的解释性分析。依次检查可否解析、调用名及次数、参数名集合、值。优先报告第一类不匹配。每题至多归入一类。读出钩子统计为模型前向时的首选变化次数，可能含分段预填充位置，不能直接当作独立改对题数。相同参数和相同提示的分支复用一次生成，记为 reused_blocks。特征提取中的单词元请求按设计达到长度上限，不等同测试轨迹截断。
8. 区间按同题的对错差值做 20,000 次配对重采样。精确双侧概率按不一致题数计算。只有一次训练和一种顺序，区间没有覆盖训练种子、题组排序、量化及批处理数值波动。零个不一致时重采样区间会退化到零，不证明等效性。
