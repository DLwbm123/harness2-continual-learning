# 三路无终局反馈顺序学习的复核

## 从匿名记录重算

在本目录用 Python 3.10 或更新版本加载 recorded/summary.json，把其中 score 和 paths 分别传给 summarize.summarize。返回每族初始和最终成绩、旧族学完时至终点的配对变化、方法之间的配对变化。每族列表内同一位置代表同一道题。新族 E 从未训练，不能计入旧任务遗忘。observations、菜单、实例标识、模型、优化器以及任务文本均不随记录发布。

~~~python
import json
from pathlib import Path
from summarize import summarize
record = json.loads(Path("recorded/summary.json").read_text())
report = summarize(record["score"], record["paths"])
print(json.dumps(report, indent=2))
~~~

## 完整重跑的前提

- 依 [327](../phase327/REPRODUCE.md) 和它的历史依赖准备合规取得的 ALFWorld train、公开执行器模板、数据排除清单、模拟器和 Python 运行环境。这里只需 327 工作目录的原始拆分元数据、未接触胜负的模拟器、模板及运行依赖，不加载 327 参数、评分或干预。本轮模型来自 Qwen 官方 Qwen3-4B 与 Qwen3-Embedding-0.6B，独立于先前 8B。分支共用同一套只读模型。
- 新建空工作目录。历史 327 已物化目录位于同级 trial327，可按本地实际位置调整 configure.py 与 split.py 的路径。复制本轮源文件。写入初始字节数 baseline（空目录为 0）、start 和 deadline（UTC Unix 时间戳整数秒，后者为前者加 82800），不得以重试重置时钟。在新工作目录执行 configure.py 和 split.py。目录中的 setup.sh 仅供原本地环境使用，异地应调整头文件和运行时目录。历史模板、第三方包和缓存均须自行准备。
- prepare.py 只下载权重、模型配置和分词器，带尺寸与磁盘限制。resume.py 只针对已有的 4B 权重文件分片进行分段续传，不能和原下载器一起写同一文件。下载应另设受总截止时间约束的超时。准备完毕后要有 prepared。用户已具备相同模型时可用只读链接代替下载。只加载本地配置，禁止下载执行远端代码。
- 选择一张足够空闲的物理 GPU，设 CUDA_VISIBLE_DEVICES 为单个数字，复用 setup.sh 离线环境，限制到两个逻辑核并降低调度优先级。以独立会话启动 guard.py，标准输入断开，日志写入本工作目录。guard.py 负责唯一进程组、超时、磁盘保护和本组进程采样。flow.py 在每个 GPU 阶段开始前检查空闲量，并顺序调用 sample.py、learn.py 和 encode.py。各阶段已提交的产物可原位恢复。不要在已封存的目录里修改策略或选择。
- score.py 与 summarize.py 只在 sealed、evaluated 都存在后运行。计分时重放全部动作并检查每步公开观察、菜单、自然终止和上限。guard.exit 为零后，collect.py 仅导出匿名诊断、成本和二值分数。匿名导出不允许包含原始场景和训练文本。
- 本轮采用四个顺序训练族，每族一个批次，每题四次采样。COMP 的对照采用原文 §3.2 独立无记忆采样参考梯度，附录 A.4 中的回放估计未混入。只有本次三路之间相同的划分和评测可以直接配对。小规模结果不能等同原论文的完整多种子训练。
