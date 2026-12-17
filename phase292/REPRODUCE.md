# 如何核对三科持续自训练

[预先登记的设置](LOCK.md) · [实验结果](README.md) · [论文附录 E](https://arxiv.org/pdf/2605.09315#page=21)

## 从匿名结果复算

从项目根目录进入本目录。使用 Python 3.12、NumPy 2.2 和 Matplotlib。前一条命令只读逐题匿名指标与训练摘要，后一条命令按汇总重画图。无需 GPU、原始试题、标准答案或网络。

```bash
python score.py
python plot.py
```

[逐题记录](recorded/outcomes.json)中 s0 是未训练，a 是共用的第一阶段，b 和 be 为生化结束后的普通版和 EWC 版，c 和 ce 为口腔结束后的对应状态。每个数组按解剖、生化、口腔排列，每科每个位置对应不同检查点的同一道题。ok 为答对，invalid 为未提取到合法答案，cap 为达到生成上限。后两类可重叠，统计时不能简单相加。最终分母固定为每科 320。终点差和遗忘差分别按 3 科与 2 科等权，先在同一道题的各时点做差，再按科内配对重抽 20,000 次。区间没有校正多重比较，只覆盖本次固定训练和题序下的抽题不确定性。

[训练摘要](recorded/training.json)中 g1、g2 为两个分支共享的解剖、生化训练池，g3、g3e 为两分支分别生成的口腔池。fit 下各数组顺序为实际优化器步。penalty_grad_rel 为剪裁前 EWC 惩罚项梯度范数与语言建模梯度范数的比值。fisher1 和 fisher2 给出本阶段 Fisher 总量与衰减累计总量。运行报告保留每阶段有效样本、更新步数、惩罚和参数位移。

## 重建输入

1. 只在独立评分端准备 [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa/tree/91c6572c454088bf71b679ad90aa8dffcd0d5868) 的 train 与 validation。将相同版本、原始行序的 Parquet 存在项目的 `runs/phase112` 目录下，命名为 `train.parquet` 和 `validation.parquet`。不用官方 test。
2. 环境需要 PyArrow。本目录执行 `python split.py`，调用[已有的文本和近重复过滤规则](../phase112/prepare.py)，不读答案。validation 先进入排重，再处理四科 train，取前三科，排除历史抽样前缀。脚本核验各科计数。接着执行 `python prepare.py`，生成训练题和单独的无答案留出输入。私有目录位于 `runs/phase292`。
3. 只能把 `train0.json` 至 `train2.json` 和 `eval0.json` 至 `eval2.json` 六个输入放入执行端的 data 目录。key 文件、行号、原始表与评分程序都留在评分端。实验执行端严禁读取留出答案。训练正确性判定使用训练题标签。

## 单卡执行

采用独立数据盘目录，当前工作目录直接包含已有的环境脚本 env.sh 与只读模型目录 trial247/base。需要本地 Qwen3-4B-Instruct-2507、支持 NF4 的 NVIDIA GPU、Python 3.12.3、Torch 2.8.0、Transformers 4.55.2、NumPy 2.2.6、常规依赖及 [增量依赖](requirements.txt)。准确版本见训练摘要。使用项目的 [control.py](../phase64/control.py)，置于 trial64 子目录。训练与评测均在本地推理，底座始终冻结，只有适配器需要训练。

新运行必须在空白目录上设置初始时间和实际用量，先核对挂载、剩余容量、写读探针与物理 GPU。原运行以 /data 为挂载，编号 292。setup 需要在数据与依赖传入前执行一次。将下列步骤置于项目的中性运行入口中，不得重置既有运行的时间或删除结果。

```bash
umask 077
test ! -e trial292 || exit 1
base=$(du -s -B1 . | cut -f1)
now=$(date +%s)
mkdir -p state trial292/{data,tmp,cache,snap,report,deps}
echo "$base" > trial292/baseline
echo "$now" > trial292/start
echo "$((now+81500))" > trial292/deadline
```

将本目录的 start.sh、guard.py、experiment.py 和 fit.py 复制到 trial292，三项增量依赖隔离安装到 trial292/deps。每次启动前复核可用显存。原运行在同一个预算内依次用下列两个入口，第二个入口需要第一个正常结束。再次进入时只恢复已经成批或成阶段保存的状态，禁止并发。代码通过同一张卡的索引、设备 UUID、进程组硬超时与存储检查约束资源。

```bash
echo 0 > trial292/mode
bash trial292/start.sh 1 > trial292/run1.log 2>&1 || exit 1
echo 1 > trial292/mode
bash trial292/start.sh 2 > trial292/run2.log 2>&1
```

第一科共享一次训练，两个分支第二科也使用相同的入训轨迹，区别从第二科梯度开始。每阶段按打乱后的顺序只看一遍正确轨迹，梯度累积时按目标词元总数归一化。Fisher 的计算见 [fit.py](fit.py)。最后一科之后没有下一次更新，省略不影响结果的末尾 Fisher。执行端按批保存原始推理训练轨迹及适配器到 snap，仅作本地恢复。不要上传或公开这些文件。

将执行端 report 目录下的 JSON，以及同级的 start、baseline、deadline、budget.json、increment.jsonl、storage.jsonl、exit1、exit2 取回到独立评分端的 runs/phase292。在数据盘上用 `du -s -B1 trial292` 取退出后的目录实际占用，把首列整数保存到评分端同目录的 close_bytes。依次执行 `python collect.py`、`python resources.py`、`python score.py`、`python plot.py`。只发布汇总和匿名作答标志。

## 边界

模型、题号和硬件与论文不一致。论文没有明确 LoRA 插入层、完整提示、初始评测的解码细节或 Fisher 中逐词损失的归一化。采用本项目事前固定的选择，不用分数选种子。采样使用同批次同起点随机数，生成分叉后仍可能存在采样波动。单次结果不要外推到其他顺序、骨干和无标签反馈。

## 补充诊断

看到第一条跨科转移后，增加了两个描述性分解。对前两科分别按各自刚学完后两组都正确、都错误、判断不同分组，再统计终点数目。另将终点净变化按两边格式都合法与其他情形分开。前者按正确性而非具体选项分组，两项都用固定预测复算，不参与训练、筛选、调参或主比较。
