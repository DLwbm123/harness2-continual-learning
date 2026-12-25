# 复核说明

离线运行 `python3 -B analyze_order.py`，由 [匿名结果](recorded/summary.json) 生成 [对照统计](recorded/comparison.json)。需保留相邻的 phase311 和 phase309 目录。fresh_rates 与 fresh_pairs 是新增 144 题的主结果。transfer_pairs 仍是此前 84 题。retention_pairs 和各臂 first、mid、second、retention 对应 36 道旧题。

## 如何解读

- base 为未训练起点。priorA、priorD、priorM、priorP 是 [311](../phase311/) 的冻结终点，未在新题上再学习。A、D 是新的采样种子正序两路，C、E 是反序两路。
- `fresh` 里每条路径含六条 24 位字符串，每位为同一题的成败。族按放置、清洗、加热、冷却、灯下检查、双物体排列，反序训练也按这个顺序保存成绩。order 和 train 另存实际到达顺序与按时间记录的批次。数值含义见 [311 的指标说明](../phase311/REPRODUCE.md)。
- 统计每对路径的逐题改对和改错。正负号始终按比较名左侧减右侧。按族有放回配对重抽样，详细算法见 [309 的复算说明](../phase309/REPRODUCE.md)。六个族、两个采样种子和两个顺序不构成完整的独立重复，区间只表示本次任务族敏感性。
- 时间统计中额外 144 题的各次独立评测单列于 extra_audit_seconds。四路此前的采样机会相同，实际消耗可不同。

## 从原模型开始

1. 依次使用 [309](../phase309/REPRODUCE.md)、[310](../phase310/REPRODUCE.md)、[311](../phase311/REPRODUCE.md) 的代码生成方式还原 311 运行目录。只需训练 311 的四路以获得本轮需额外评测的四份冻结适配器。它们不参与新训练的参数初始化。出于数据边界，公开仓库不带恢复文件。
2. 在新的空运行目录放入本轮 build_order.py、reserve.py 和 PLAN.md。建立到既有只读资源的链接。在 previous 目录放置四个上轮适配器的只读链接 A.pt、D.pt、M.pt、P.pt。执行 `python3 -B build_order.py 上轮运行目录 .`、`python3 -B cohort.py`、`python3 -B reserve.py`。先核对原分区与 311 一致，再核对新题与旧目录无交叉。新划分只依赖数据目录结构，不能按模型表现筛题。
3. 沿用 309 的运行环境和守护程序。先依次评测共同起点、四份既有适配器。分别重建初始适配器和空优化器，完成两路新训练。每张卡负责原起点的一半和新增起点的一部分，新增起点的 80 与 64 题拼合成 144 题。只有传递给训练采样器的随机种子和任务到达次序变化。为每个场景固定批次与伪随机数流，两条策略可能走向不同的后续状态。
4. 全部结束后，在新运行目录中使用 311 的 collect.py 和本目录 collect_order.py。执行 `python3 -B collect_order.py` 输出汇总。它检查独立题目目录、臂身份、族顺序、更新边界、端点评分与资源限制。不会导出轨迹或训练文本。
