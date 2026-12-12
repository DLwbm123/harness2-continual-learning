# 这些分数到底在测什么

当前系列从 Harness² 的一个问题出发。第一次靠外部说明或工具完成后，能否把有用经验保留下来，让下一次请求用更少的帮助完成，同时避免把旧规则用在陌生任务上？下面三套语料上的测试是为这个问题构造的。它们没有复现 Harness² 原论文的排行榜，也没有测同一个指标。

|数据及任务|一次请求、一项任务和一次更新|交付时能看到什么|学完后如何评分|
|---|---|---|---|
|[BANKING77](https://huggingface.co/datasets/PolyAI/banking77) · [普通流](phase64/README.md) · [新任务](phase65/README.md)|一次请求是一条银行问题。普通流每批换一版路由表，任务流还让不同的意图集合先后出现和重访|用户文本。长输入有 77 项目录，短输入没有。执行程序使用当前路由表。答完一批才得到队列回执，每个回执兼容七个意图|同一意图选择分别经过当前和下一版路由，两次都派对。另核对精确意图|
|[CLINC150](https://aclanthology.org/D19-1131/) · [外部迁移](phase69/README.md)|一次请求是一句指令，闭集 150 个意图。每批可以保持真实领域不变，也可以改变各意图的服务队列|和银行相同的两种输入。当批回执是十个领域或十个队列之一，兼容 15 个意图|稳定条件要求意图精确正确。变动条件要求两版都派对|
|[Schema-Guided Dialogue](https://research.google/pubs/towards-scalable-multi-domain-conversational-agents-the-schema-guided-dialogue-dataset/) · [多轮](phase71/README.md) · [新服务](phase78/README.md)|一次请求从用户开始说话到首次调用之前。每轮决定还缺什么，再把已得到的字段保留到下一轮。新服务试验按服务分组到达|给定服务和操作。模型看当前用户发言和前一句系统发言。第 71 阶段事后还看结构化追问标记，第 78 阶段主方法不使用这项标记|比对每轮的必填字段集合。中途错一次，整段就失败。没有核对字段具体取值或真实 API 的执行结果|

## 用两条记录看区别

- 银行第 879 行原始回执为队列 4。这个队列允许意图 20 和 46 等七个选择。模型先选了 20，直到第五批后有新的跨版邻居证据，才把旧目标改成 46。没有人把这条原问题再送来一次。另一个问题被改错了，见[两次写入与两次交付](audit/EXAMPLES.md)。
- 对话第 12151 行有两个必填字段，用 A、B 表示。独立标注显示三轮已得到的集合为 **空 → B → A、B**。第 71 阶段主方法为 **空 → A、B → A、B**。它最后看起来都正确，却会提前一轮通知可以调用。冻结长提示及最早允许轮学习对照均在这段对话全对。第 13012 行则是学习分支三轮全对，冻结长提示在首轮提前记入 A。按 [index 查看数字记录](phase71/recorded/decisions.jsonl)，字段 A 和 B 分别对应位 0、1。最后一次实际预测在 answers 的末组，长提示、最早允许轮、主方法分别对应零起始列 0、3、8。例子是在结果出来后挑选来解释计分的，出现频率请看[完整统计](phase71/RESULTS.md)。

## 如何判断有没有持续学习

1. **到达时交付**。先锁定这一批预测，才能使用本批允许看到的回执。首次接触完全陌生意图时，旧经验有可能显著有害。
2. **重访和保持**。对未用于训练的相同请求，比较刚学完和学完后续任务时的变化。到达的不同批次本身难度不同，不能直接相减当遗忘率。
3. **撤下帮助**。分别运行长说明、只用已学参数、先短后按需恢复目录。相同预算的随机恢复可以检查收益是否来自选择方法。部署输入下降和整个历史加部署的总成本分开计量。
4. **反馈边界**。这些实验使用弱监督。前两套任务的队列回执由评估侧根据已有标签生成，后者来自已完成的服务对话。完整参考只用于事后评估。没有完全摆脱反馈，也没有把模型自己打分当成正确性证明。

本地 Qwen3-Coder-30B-A3B-Instruct-FP8 是运行这些实验的模型。这里的慢学习更新附加在决策位置的参数，原始权重只读。外部程序管理目录、历史、状态和何时启用参数。它与原始模型的 MoE 专家是否带来额外收益是两个独立问题。[证据边界](CONSOLIDATION.md) · [研究背景](SCOPE.md) · [资源记录](RESOURCES_53.md)

## 来源和许可

- BANKING77 取自 PolyAI 的[固定修订](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6)，依据 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，[Casanueva 等](https://arxiv.org/abs/2003.04807)。去重、留出和重排见[制备脚本](phase58/prepare.py)。
- CLINC150 取自 Larson 等的[固定分区](https://huggingface.co/datasets/clinc/clinc_oos/tree/155b9c710419136e17307b80d0a13e68cd46b4ec/plus)与[其领域表](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/domains.json)，依据 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。删除域外项、重新编号与去重见[制备脚本](phase69/multidata.py)。
- Google 的 Schema-Guided Dialogue 只截取使用的服务前缀。数字状态、历史位置与这里的匿名例子依据 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供，[来源及改动](phase71/recorded/NOTICE.md)。

上述试验中的版本变化、到达顺序、模型选择、适配器和对照由研究程序设置。公开结果不重发原始文本。
