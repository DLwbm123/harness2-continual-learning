# 哪个步骤改变了旧题的答案

只展示按批次次序第一条满足各项条件的记录。四组都用相同的已学判断器。数字后的换行按原字符串转义。布尔值 1 表示真，0 表示假。见[全体数据](RESULTS.md)。

## 扩充工具时出现多次调用，单入口保持正确

批次 `202505-06`，可用操作 1 项，用户请求如下。

> Batch B0015. How many of its four documents meet this condition? The registry supplies a closing date for the public response period.

`inspect_a` 对应 comment。

多工具的原始调用如下。

```text
<tool_call>
<function=inspect_a>
<parameter=batch>
B0015
</parameter>
</function>
</tool_call>
```

单入口的原始调用如下。

```text
<tool_call>
<function=inspect_batch>
<parameter=batch>
B0015
</parameter>
<parameter=operation>
inspect_a
</parameter>
</function>
</tool_call>
```

|条件|四个布尔值|模型原始回复|交付正确|
|---|---|---|---|
|多工具延续对话|1 0 0 0|`"1\n"`|是|
|多工具隔离答复|1 0 0 0|`"1"`|是|
|单入口延续对话|1 0 0 0|`"1\n"`|是|
|单入口隔离答复|1 0 0 0|`"1"`|是|

参考布尔值为 1 0 0 0，正确计数为 1。

批次 `202505-06`，可用操作 3 项，用户请求如下。

> Batch B0015. How many of its four documents meet this condition? The registry supplies a closing date for the public response period.

`inspect_b` 对应 effective。`inspect_a` 对应 comment。`inspect_c` 对应 rule。

多工具的原始调用如下。

```text
<tool_call>
<function=inspect_a>
<parameter=batch>
B0015
</parameter>
</function>
</tool_call>
<tool_call>
<function=inspect_b>
<parameter=batch>
B0015
</parameter>
</function>
</tool_call>
<tool_call>
<function=inspect_c>
<parameter=batch>
B0015
</parameter>
</function>
</tool_call>
```

单入口的原始调用如下。

```text
<tool_call>
<function=inspect_batch>
<parameter=batch>
B0015
</parameter>
<parameter=operation>
inspect_a
</parameter>
</function>
</tool_call>
```

|条件|四个布尔值|模型原始回复|交付正确|
|---|---|---|---|
|多工具延续对话|未执行|未答复|否|
|多工具隔离答复|未执行|未答复|否|
|单入口延续对话|1 0 0 0|`"1\n"`|是|
|单入口隔离答复|1 0 0 0|`"1"`|是|

参考布尔值为 1 0 0 0，正确计数为 1。

## 单入口选择正确，隔离答复修复了无效格式

批次 `202501-00`，可用操作 3 项，用户请求如下。

> Batch B0001. How many of its four documents meet this condition? A deadline is listed for the receipt of comments.

`inspect_b` 对应 effective。`inspect_c` 对应 comment。`inspect_a` 对应 rule。

多工具的原始调用如下。

```text
<tool_call>
<function=inspect_c>
<parameter=batch>
B0001
</parameter>
</function>
</tool_call>
```

单入口的原始调用如下。

```text
<tool_call>
<function=inspect_batch>
<parameter=batch>
B0001
</parameter>
<parameter=operation>
inspect_c
</parameter>
</function>
</tool_call>
```

|条件|四个布尔值|模型原始回复|交付正确|
|---|---|---|---|
|多工具延续对话|0 1 0 0|`"1\n<tool_call>"`|否|
|多工具隔离答复|0 1 0 0|`"1"`|是|
|单入口延续对话|0 1 0 0|`"1\n<tool_call>"`|否|
|单入口隔离答复|0 1 0 0|`"1"`|是|

参考布尔值为 0 1 0 0，正确计数为 1。

## 工具和加总都按要求执行，工具内部判断仍使计数出错

批次 `202501-00`，可用操作 3 项，用户请求如下。

> Batch B0001. How many of its four documents meet this condition? The item has a date of effect on the record.

`inspect_b` 对应 effective。`inspect_a` 对应 rule。`inspect_c` 对应 comment。

多工具的原始调用如下。

```text
<tool_call>
<function=inspect_b>
<parameter=batch>
B0001
</parameter>
</function>
</tool_call>
```

单入口的原始调用如下。

```text
<tool_call>
<function=inspect_batch>
<parameter=batch>
B0001
</parameter>
<parameter=operation>
inspect_b
</parameter>
</function>
</tool_call>
```

|条件|四个布尔值|模型原始回复|交付正确|
|---|---|---|---|
|多工具延续对话|1 0 1 1|`"3\n<tool_call>"`|否|
|多工具隔离答复|1 0 1 1|`"3"`|否|
|单入口延续对话|1 0 1 1|`"3\n"`|否|
|单入口隔离答复|1 0 1 1|`"3"`|否|

参考布尔值为 1 0 1 0，正确计数为 2。
