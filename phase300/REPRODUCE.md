# 如何复算

在本目录运行 `python3 -B report.py` 可从匿名数据复算所有 FSR、AMR 和逐题配对差异。完整轨迹、权重及环境数据不在仓库中。读出更新和筛选只用学习集，评估评分不进入更新。运行后另用 `audit.py` 检查同题轨迹差异。

## 单卡重跑

1. 取得[作者的匿名发布版](https://anonymous.4open.science/r/EvoTrace-20271)，保留其 evobench、data/ae_sop/v1 与 LICENSE 的相对布局。按发布包条款使用。内部模块称 EvoBench。准备过程依赖 115 个流程族的固定配置，若官方改变了该版本，样本数和中位数检查可能报错。
2. 在原仓库内执行 `python3 -B stage.py RELEASE_ROOT RUNTIME`，传入上游根目录和新的空运行目录。只提取所需标准库模块和所选流程族的数据。用命名空间导入，省略会加载其他方法的两个包级入口。原样保留运行器、工具执行、轨迹重放、指标和控制组实现。把本目录中的 player.py、slow.py、experiment.py、guard.py、start.sh、run_stage.py 复制到 RUNTIME。stage.py 还会拿取本项目早先的四个依赖文件。原始发布包、原始轨迹及评分明细留在私有运行目录。
3. 以 RUNTIME 作为工程根目录中的 trial300，工程根还要提供 state 目录、trial247/base 下的 Qwen3-4B-Instruct-2507 权重，以及设置本地依赖的 env.sh。运行时为 Python 3.12、PyTorch 与 Transformers，bfloat16，SDPA，单个前向最后位置的受限数字 logits。需要 NVIDIA GPU、GNU timeout 及支持项目存储守护程序的 Linux 主机。与本次相同的调度脚本绑定物理设备 4 和数据卷。每次独立重跑记录自己的初始准备时刻，将该 Unix 秒写入 trial300/origin，同一次实验重试沿用原时钟。以工程根为当前目录运行 `python3 -B trial300/run_stage.py 0`。运行前检查设备、剩余空间及运行目录权限。
4. 脚本按四段依次拟合，先冻结当前状态再测留出实例，每道题创建新的执行视图。若要核对本地执行环境，可隔离运行 `python3 -B check_env.py RUNTIME`，仅对学习集使用上游参考调用进行评分器自检。该程序不保存或向策略提供任何参考动作。
5. 正常退出后，`python3 -B collect.py RUNTIME` 输出匿名结果的 JSON，`python3 -B audit.py RUNTIME` 输出动作差异摘要。将其分别存到复算目录的 recorded/summary.json 和 recorded/audit.json。不同硬件和依赖版本的数值差异可能改变临界动作。
