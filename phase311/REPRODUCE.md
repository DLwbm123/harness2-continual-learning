# 复现和指标

## 离线分析

本目录和 [309](../phase309/) 使用相同的族顺序、二进制评测记法和配对统计。需要相邻的 309 目录中的 `analyze.py`。运行 `python3 -B analyze_events.py` 直接复核 [匿名结果](recorded/summary.json)，与 [计算结果](recorded/comparison.json) 对照。环境、模型和原始任务不参与离线复核。

- `first` 和 `second` 分别是各族第一次和第二次单独学完即刻的旧题成绩。`mid` 在首次六族都结束时、再次学习之前，在同一批旧题上测量。`retention` 是第二遍六族都结束时的旧题成绩。`transfer` 是未参与更新的 84 道迁移题。所有评测均关闭经验偏移。
- 每个 6 位或 14 位字符串按同一族内顺序记胜负。gained 和 lost 以比较式右侧为参照，分别是左侧改对和改错的数量。moves_by_family 对应每族的两个数量。excl_family_pp 对应依次排除每族后的成功率差。六族配对重抽样只作描述。
- cycle1_acquisition 是 first 相对起点，cycle1_retention 是 mid 相对 first。cycle2_acquisition 是 second 相对 mid，包含再次接触本族前其他族的影响。cycle2_retention 是终点相对 second。最后一族在末次更新后不存在额外训练，last_group_drift 检查相邻评测的差异。
- `columns` 描述每臂的 36 行训练记录。final_active 统计最终回报非恒定的组，active 是实际提供非零优势的组。optimistic_tail 统计从当前动作开始再没新增进展但仍得到正优势的决策。positive_weight 为正优势动作总数。规则满分轨迹仅说明训练侧分数为 1。
- step_kl、step_flips、step_probes 衡量在本批实际访问的相同前缀上，撤掉外部引导后参数更新造成的条件分布变化、首选动作翻转次数和多选样本数。只核查三个抽样时点。argmax_flips 衡量采样时外部引导本身的即时作用，不能与 step_flips 混用。另列实际学习率、缩短次数、重算 logp 最大差。
- with_guide 和 without_guide 分别为每组后两次和前两次采样的平均规则回报。A 和 D 两半都没有引导，M 和 P 在有历史统计时后半才有偏移。role_gap 在已有历史的批次内先后两槽减前两槽，再按批次平均。不能据此判定内化效果。
- 输入计数为至最后一个训练批结束的非填充词元，含响应检查、已发生的中间评测和反向时的重算。每路用时合计已提交阶段和终点评测，整轮用时含准备和起点。

## 从原始模型重建

1. 按 [309 说明](../phase309/REPRODUCE.md) 准备同样的资源和空目录。用 [310 的生成脚本](../phase310/prepare.py) 从 309 源码生成具有放置修正的中间源码到另一个空目录。无需训练 309 或 310。
2. 将 311 的 `build.py`、`policy.py`、`events.py`、`check.py`、`PLAN.md` 复制到新运行目录。在该目录执行 `python3 -B build.py 中间源码目录 .` 和 `python3 -B cohort.py`。确认清单与原分组完全一致。在安装训练依赖的环境中执行 `python -B check.py`。该检查只用 CPU 上的合成小策略，验证轨迹长短不同、历史延迟生效、置换对照及零信号批的情形。
3. 按 309 所述，把数据、权重、两个环境设置为只读共享资源，准备保护程序和独立时钟。两路各自使用一张卡，SLOT 仍取 5、7。训练入口由 build.py 生成，沿用真实环境、模型适配器、起点与终点评测。新策略由 policy.py 实现。首次遍历结束时会额外测量 36 道探测题。守护程序仍由 309 提供。
4. 两张卡都结束且守护程序退出码为 0 后，在运行目录执行 `python3 -B collect.py`，将标准输出保存为 recorded/summary.json。再在具有训练依赖的 CPU 环境执行 `python -B parameter_check.py`，核对各适配矩阵更新。只发布匿名统计，不公开可恢复状态、训练文本或权重。
