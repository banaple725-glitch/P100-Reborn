# Multi-GPU scheduling / 多卡调度

[Topic guide / 目录](../OPTIMIZATIONS.md) · [Timing / 计量](04-measurement.md)

With explicit host staging, worker results pass through host buffers before the consuming card can use them. A copy can run while another card computes. What matters to the next step is the last required dependency and whether the buffer is still owned by a previous transfer.

显式 CPU 中转时，工作卡结果经主机缓冲送到消费卡。复制可以与其他卡的计算重叠。下一步开始的时刻取决于最晚就绪的必要依赖，以及缓冲区是否仍归上一批传输使用。

1. R28 grouped work by rank and R29 bound the dispatch keys. Read the [expert plan](../v2/engine/p60_moe_plan.cuh) for the distinction between logical expert IDs and physical ownership. 分包和分派要保持逻辑专家 ID 与物理归属的区别。
2. R30 staggered reception. R31 shared panels. R32 grouped eight-row returns and submitted worker work earlier. Compare [host staging](../lab/prototypes/host_stage.cu), [duplex events](../v2/engine/p60_duplex.cuh) and [device issuers](../v2/engine/p60_device_issuers.cuh). 错开收件、面板复用和提前提交都要维持事件代次，不能覆盖未消费的结果。
3. R33 addressed host-side stalls. Look up `p60_table_residency.hpp` and `p60_thread_memory.hpp` in the [native delta](../native/r28-to-r33-gap-map.patch). The code checks page residency, touches missing ranges and restores access hints. Placement depends on the OS and NUMA configuration. R33 在准备阶段检查页驻留、按区间补读并恢复访问提示，行为受 OS 和 NUMA 配置影响。

The measured difference between complete builds includes all changes. There is no isolated tok/s credit for one kernel or memory hint. 整体差额无法精确分摊给单个内核或内存提示。
