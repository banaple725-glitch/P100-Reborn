# Performance engineering / 性能工程

[Topic guide / 目录](../OPTIMIZATIONS.md) · [Conditions and complete table / 条件与成绩](../BENCHMARKS.md)

For one response, divide the number of output intervals by the elapsed time between first and last arrivals. For the three accepted tasks, sort the three rates and take the middle value. Keep the control and the trial separate.

每条流用输出间隔数除以首末到达时间差。三题分别取得速率，排序取中间一项。对照与候选各自计算。

| Frozen R33 task / 正式题目 | Visible tokens / 输出数 | tok/s |
|---|---:|---:|
| handover | 3,300 | 98.908750 |
| capacity | 3,246 | **99.502561** |
| drill | 3,058 | 99.607523 |

Example using the first task / 以第一题为例

~~~text
(3300 - 1) / (39.200535828014836 - 5.846560463076457) = 98.90874967 tok/s
~~~

The later `r33-map-rowcast` candidate reached 99.942013. Its paired `r33-gap-map` control reached 100.248694. The trial needed to beat both the existing record and the paired control, so it did not advance. The latter value is a historical reference only. Full task rates, 128-token probes and rolling minima have different windows.

后续 rowcast 的候选中位为 99.942013，同场 gap-map 对照为 100.248694。候选须同时超过旧纪录和当场对照，因此未晋级。过百值只作历史参考。整题、128 Token 短测和滚动最小值不能混排。

Use [trace matching](../lab/benchmarks/trace_budget.py) to align positions. [Join bounds](../lab/benchmarks/join_bounds.mjs) and [tail attribution](../lab/benchmarks/join_tail.mjs) distinguish overlapping work from delay at a dependency. Trace clocks must be comparable. [Source rows](../evidence/native.json) · [Recount](../REPRODUCE.md).

计量时先对齐相同位置，确认时钟可比，再区分可重叠工作和真正阻塞消费的时间。局部忙时不能等量计作端到端节省。
