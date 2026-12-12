# 三项工具的实际交付记录

按照固定的批次顺序，每项只展示第一条满足条件的记录。1 和 0 代表真和假。每次请求在不同判断器之间共用第一次自由调用，各组分别生成最终答案。示例只解释执行流程，整体比较见[完整结果](RESULTS.md)。

## 末次独立增量四份全对而压缩历史交付错误，两组忠实汇总

批次 `202501-02`，安装了 3 项工具。用户请求如下。

> Batch B0003. How many of its four documents meet this condition? A deadline to send comments is recorded.

`inspect_b` 为 rule，`inspect_c` 为 effective，`inspect_a` 为 comment。目标操作为 comment。模型首轮原文如下。

```text
<tool_call>
<function=inspect_a>
<parameter=batch>
B0003
</parameter>
</function>
</tool_call>
```

|判断器|四项判断|模型独立交付|精确正确|
|---|---|---:|---|
|冻结|0 0 0 0|0|是|
|末次独立增量|0 0 0 0|0|是|
|仅共享|0 0 0 0|0|是|
|正文路由|0 0 0 0|0|是|
|压缩历史|1 0 0 0|1|否|

事后参考为 0 0 0 0，应交付 0。

## 压缩历史四份全对而末次独立增量交付错误，两组忠实汇总

批次 `202508-09`，安装了 3 项工具。用户请求如下。

> Batch B0056. How many of its four documents meet this condition? An effective date appears in the record.

`inspect_a` 为 comment，`inspect_b` 为 effective，`inspect_c` 为 rule。目标操作为 effective。模型首轮原文如下。

```text
<tool_call>
<function=inspect_b>
<parameter=batch>
B0056
</parameter>
</function>
</tool_call>
```

|判断器|四项判断|模型独立交付|精确正确|
|---|---|---:|---|
|冻结|0 0 0 0|0|否|
|末次独立增量|1 1 1 1|4|否|
|仅共享|1 1 1 1|4|否|
|正文路由|1 0 1 1|3|是|
|压缩历史|1 0 1 1|3|是|

事后参考为 1 0 1 1，应交付 3。

## 正文路由四份全对而末次独立增量交付错误，两组忠实汇总

批次 `202501-07`，安装了 3 项工具。用户请求如下。

> Batch B0008. How many of its four documents meet this condition? The record includes a day for the change to go into effect.

`inspect_a` 为 rule，`inspect_c` 为 effective，`inspect_b` 为 comment。目标操作为 effective。模型首轮原文如下。

```text
<tool_call>
<function=inspect_c>
<parameter=batch>
B0008
</parameter>
</function>
</tool_call>
```

|判断器|四项判断|模型独立交付|精确正确|
|---|---|---:|---|
|冻结|0 0 0 0|0|否|
|末次独立增量|1 1 1 0|3|否|
|仅共享|1 1 1 0|3|否|
|正文路由|0 1 1 0|2|是|
|压缩历史|1 1 1 0|3|否|

事后参考为 0 1 1 0，应交付 2。

## 末次独立增量在安装新工具前正确，安装后出错

批次 `202501-01`，安装了 1 项工具。用户请求如下。

> Batch B0002. How many of its four documents meet this condition? The filing includes a public comments deadline.

`inspect_a` 为 comment。目标操作为 comment。模型首轮原文如下。

```text
<tool_call>
<function=inspect_a>
<parameter=batch>
B0002
</parameter>
</function>
</tool_call>
```

|判断器|四项判断|模型独立交付|精确正确|
|---|---|---:|---|
|冻结|0 0 0 0|0|否|
|末次独立增量|0 1 0 0|1|是|
|仅共享|0 1 0 0|1|是|
|正文路由|0 1 0 0|1|是|

事后参考为 0 1 0 0，应交付 1。

批次 `202501-01`，安装了 3 项工具。用户请求如下。

> Batch B0002. How many of its four documents meet this condition? The filing includes a public comments deadline.

`inspect_c` 为 effective，`inspect_b` 为 rule，`inspect_a` 为 comment。目标操作为 comment。模型首轮原文如下。

```text
<tool_call>
<function=inspect_a>
<parameter=batch>
B0002
</parameter>
</function>
</tool_call>
<tool_call>
<function=inspect_b>
<parameter=batch>
B0002
</parameter>
</function>
</tool_call>
<tool_call>
<function=inspect_c>
<parameter=batch>
B0002
</parameter>
</function>
</tool_call>
```

|判断器|四项判断|模型独立交付|精确正确|
|---|---|---:|---|
|冻结|未调用|无有效答案|否|
|末次独立增量|未调用|无有效答案|否|
|仅共享|未调用|无有效答案|否|
|正文路由|未调用|无有效答案|否|
|压缩历史|未调用|无有效答案|否|

事后参考为 0 1 0 0，应交付 1。
