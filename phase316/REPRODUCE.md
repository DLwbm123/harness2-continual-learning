# 复核方法

## 离线统计

在本目录执行 `python3 -B compare.py`。依赖为标准库、[309](../phase309/analyze.py) 的整族重抽样函数、[312b](../phase312b/recorded/summary.json) 与 [312c](../phase312c/recorded/summary.json) 未训练基线、[315](../phase315/recorded/summary.json) 的前 24 题，以及本轮 recorded/summary.json。输出 recorded/comparison.json。无需模型或原始交互。

- additional 是事先指定的剩余 60 题，all 是追加到 315 之前 24 题之后的完整 84 题。数据中按每个序号先列放置、清洗、加热、冷却、灯下检查、双物体，再递增序号。
- B 为未训练基线，U 与 C 为 315 两条训练路线，后缀为检查点阶段数。两个 streams 共享场景与模型，按两组回退随机数分开。counts 计成功和任何回退的题目数。paired 中 gained 为只有左侧成功，lost 为只有右侧成功。no_heat 排除全部加热场景。neither 是两路都无随机回退的事后子集，不能把条件差值视作因果效应。
- overall 中以每道题两次差值的均值计权。same_gain 和 same_loss 指同一道题两次都改对或都改错。opposite 指同题一次改对一次改错。exclude_family_pp 的六个值分别删去一个任务族，索引 2 对应加热。family_interval_pp 是把六个族作为配对单位、有放回抽取六次的百分位区间。完整枚举所有有序组合。同一族的两个回退流一起抽取，不估计新的训练种子、房间或任务族的误差。
- retention 中 early_old 比较第二阶段与初始模型，kept_old 比较最终与第二阶段，end_old 比较最终与初始。acquired 和 acquired_lost 分别计前两族中原先失败、第二阶段成功的题，以及其中第六阶段又失败的题。new_before、new_learning、end_new 对后四个族作对应比较。它们只描述这一段序列。

为解释同一模型两次分数的变化，运行期间增加了事后描述项 between_streams。它逐题比较同一路线在后一次相对前一次的变化。changed_with_fallback 只表示两次中至少一次出现过随机回退。部分题在首次回退前就可能因生成中的数值差异产生不同轨迹，不能由此归因。

另在 315 的训练运行目录用 `CUDA_VISIBLE_DEVICES='' python3 -B /path/to/source_audit.py` 可复算 [source_audit.json](recorded/source_audit.json)。依赖训练时的分词器与已对齐的动作行，不读本轮评测记录。样本不含回退和不能对齐的动作，动作序列有缺口或出现新的公开进展时，清空已尝试集合。菜单按顺序精确匹配。first_return 只统计前 13 步（从 0 到 12），paths_stalled 在全程计数，首次重复命令才进入 first_repeat_then_gain。后者检查从这一动作到下一缺口、终点或采样上限的公开进展，不代表整题成功。prior_word 统计当前目标中是否包含以往训练场景中可拾取的物品类别词，same_pair 还要求同一物品类别与位置类别组合在当前场景再次可见。词面命中不表示可迁移规则正确。

## 重新评测

1. 按 [315 的运行说明](../phase315/REPRODUCE.md) 生成相同执行环境、源码及训练终点。只需保留 U 和 C 的第二阶段与第六阶段小适配器。在本次空目录下准备相同模型、数据、已取得的模板、题号清单、运行环境及输出目录。指定两张已有足够显存的物理设备，将编号用空格分隔写入 assigned。逻辑键 5、7 分别指 U、C，与物理卡号无关。
2. 复制本目录的源码与 PLAN.md，运行 `python3 -B build.py 315运行目录 .`。将 output/entry5.2、entry5.6、entry7.2、entry7.6 以同名只读链接指向上轮 output 下对应的冻结目录。生成代码没有训练入口，评分仍使用先前的模拟器。各批在原始 84 题序列中的起始下标依次为 24、32、40、48、56、64、72、80。末批只有 4 道。
3. 使用 315 同样的进程、时间与存储保护。独立截止时间与起点相差 82,800 秒。run.py 逐一启动检查点和随机数流，在每次加载前做显存准入检查。已验证写入的批次不会在恢复后重算。模型在各轮之间退出并释放显存。
4. 完成后将 `python3 -B collect.py` 的标准输出保存为 recorded/summary.json 再复算。若只完成全部主终点，可用 gather('terminals') 只读核对终点。最终收集要求两个阶段、两组随机数和两路模型全部完成并正常退出。资源触发时可用 gather('interrupted') 只核实已完整配对的部分。
