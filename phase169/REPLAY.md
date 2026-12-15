# 复算和运行清单

## 公开数据

从仓库根目录执行以下命令。第一组只需要 NumPy。所有已公开的统计基于匿名整段正确性，不能反推出单个字段的真实答案或重建对话。若要重新评分，需自行获得 SGD 训练分区和原始实验环境。

```bash
python3 -B phase169/report.py
python3 -B phase169/series.py
python3 -B phase169/stability.py
```

- [report.py](report.py) 从每次训练的两份 s编号_组号.npz 生成 s编号.json，数组外层是主分批、移动 8 个位置后的分批。键 0、1 分别是原、区间目标。平均绝对成绩按百分数，差为百分点。新题配对先在每个操作上对各组 64 条顺序求平均，两组等权。配对区间依次为两组和两组合并，重抽操作 4,000 次，种子 123570。旧操作及净遗忘按组分别重抽，沿用[原实现](../phase153/compare.py)。同一操作、同一对话上的重复预测相互相关。
- 公共数组的 arms 按程序内分支顺序，order 为 64 × 8 到达顺序，counts 为两种普通目标、顺序和教学窗口。transfer 为目标 × 顺序 × 分支 × 分批 × 操作 × 对话。final、post 依次为旧操作最终与刚学后的整段正确指示，尾部八操作采用 32、32、32、32、32、24、24、16 段，不足 32 的右侧零填充不进入统计。base 是初始模型在本批主分批上的正确指示。pretransfer、before 在顺序轴后增设第六、第七任务后的两个检查点。其余数组是训练侧权重、稳定性和复核统计。参数文件未公开。
- [series.py](series.py) 合并三时点，eligible 仅看第五项有材料的顺序，next 取下一个操作尚未学习时的表现。该条件子集按有效顺序数汇总。[stability.py](stability.py) 只依赖第 181 次的匿名记录，统计单因子注入相对位移。s 表的主方法按对应实验设计认定，符号随阶段变化。
- [failures.py](failures.py) 只能在私有评分数据完整且首次计分已经结束时运行。公开 errors 表的行、列和判定方法见[错误分解](ERRORS.md)。[resources.py](resources.py) 从私有时间、存储、控制器退出记录汇总[运行成本](recorded/resources.json)。不包含原始进程命令、数据路径或用户信息。

## 在同样的研究环境中重建

依赖[前期缓存说明](../phase153/REPLAY.md)。工作目录以数值区分 job，远程每次把相应入口放在 trial编号/experiment.py，依赖从同目录按模块名导入。冻结适配器、engine、弱反馈、旧操作、训练视图和顺序来自之前 35、78、89、131、141、150、151、153 阶段。用同一 Qwen3-Coder-30B-A3B-Instruct-FP8 模型和 vLLM 0.10.2 单进程 eager 推理，PyTorch 默认矩阵精度沿用对应阶段。每项 3 次 AdamW 更新，普通步幅 0.0005，权重衰减 0.01，裁剪 1，固定初始种子 350。只在本地构建分区，激活采集仅传不含标注的 inputs.json。源定位表、旧用户状态、验证答案全部留在本地。


### 逐阶段入口

用 [split_new.build](split_new.py) 按表中顺序依次创建新批次。older 始终是前面批次的全部别名，采样种子等于制备编号乘 1000，lift 的采样仍用 176000。各操作在此基础上另加自身序号。所有制备作业只上传当批 inputs.json 和代码，模型激活保存在单卡节点。

|别名，每操作段数|制备|训练入口|回注|
|---|---|---|---|
|pilot 16|169 capture.py|170 runner.py|171 online.py；172 layout.py 检查旧分支差异|
|replica 32|173 capture.py|174 residual.py|175 check.py|
|lift 32|176 context.py 未过门槛，177 strict_context.py 重做|178 loop.py|179 check178.py|
|stream 24|180 strict_capture.py|181 continuation.py|182 check181.py|
|bounded 24|183 strict_capture.py|184 bounded.py|185 check184.py|
|reference 20|186 reference.py|187 absolute.py|188 check187.py|
|content 20|189 strict_capture.py|190 content.py|191 check190.py|
|forecast 24|192 strict_capture.py|193 forecast.py|194 check193.py|
|first 36|195 strict_capture.py|196 go195.py|197 check196.py|
|second 24|198 strict_capture.py|199 go198.py|200 check199.py|

采集与回注复用 phase153 的 native、inputs 和本阶段的 capture、pairs。后续制备另外需要 exact、context 或 reference。训练任务复用 phase153 的 allowed、transport、update 及本目录相应依赖。phase153 的 shared、既有缓存和历史操作路径保持原结构。首批需保存训练构造对，后续按 trial169、177、186 引用。运行器在独立进程组按原控制器设置磁盘和时限保护，见 [guard.py](guard.py)、[start.sh](start.sh)。环境和实际基线由部署端提供，与本机分区和远程原始缓存分开。

每次训练封存 out0.npz 与 out1.npz；只在复核通过后才使用 [audit.py](audit.py) 在本地按原始索引评分。两个最终批次还须通过 both() 对共同参数轨迹、新题交集和回注成员的联合检查。第 177 次起新题的末端归一化改为与引擎相同的融合算子。原始旧题、学习过程和历史结果保持不变。资源表 activation 中的数字依次为总位置数、采用路径的硬判断分歧数、旧展开式的分歧数（有此检查时）。reload 统计实际重新推理和额外整批缓存复算的检查数，两者不是独立样本。thresholds 为同一批分差额外复算的阈值决策。

### 复核指标

```bash
python3 -B phase169/quality.py
python3 -B phase169/joint.py
python3 -B phase169/tables.py
python3 -B phase169/charts.py
```

前三条只需要 NumPy，最后一条需要 Matplotlib 和可用中文字体。[quality.py](quality.py) 报告 193、196、199 各批里预测方向及仅限六候选的事后上限。[joint.py](joint.py) 根据匿名操作对应关系 clusters.json 合并两批复核，按每操作 24、36 或 60 段为分母计算终点，合计 600 段，九项操作共用两个批次。时间顺序的附加轴依次为第六、第七和第八项之后，次轴为主布局与移动布局。joint.json 的 settings 依次是原弱目标、区间目标。每项配对中的 new 和 shift 均依次报告两个学习组与合并后的操作重抽区间。

在 joint.json 中，by_operation 按匿名操作编号列出合并差值，omit_one 是依次排除一项后的均值最小值和最大值。此项只诊断是否由单个操作主导。
