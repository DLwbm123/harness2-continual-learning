# 运行说明

先启动与第三阶段一致的本地推理服务。设置 AGENT_BIN 为 OpenCode 可执行文件在 PATH 中的实际名称，OPENCODE_CONFIG 为仅启用本地 worker 的配置。在本项目的服务器环境中，中性入口名为 worker。使用第三阶段 agent_eval.py，需要上游 harness2 模块在环境内可导入。

运行 `python phase6/experiment.py OUT`，再运行 `python phase6/analyze.py OUT DEST`。存储和时限守卫包裹整个作业，包含服务启动、退出和恢复时间。完整工具事件保存在私有运行目录。公开导出只保留数值答案和去标识的行为计数。

正式作业初次启动时未设置 AGENT_BIN，执行器查找 opencode 失败，尚未创建任何求解器会话结果。恢复时为既有 worker 设置正确入口，沿用同一截止和首条已缓存的语义选择。
