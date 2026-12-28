# Long context / 长上下文

[Topic guide / 目录](../OPTIMIZATIONS.md) · [Numerics / 数值](05-numerics.md)

**261,756 restored positions + 388 recomputed positions = 262,144 occupied positions.** This describes the input at decode time. A cold run must also read and process the prefix. Restoring a snapshot and timing a decode interval answer different questions.

**恢复 261,756 个位置，再计算 388 个位置，共实填 262,144。** 这是解码开始时的输入规模。冷启动还需要读取并处理前缀。快照装载耗时和解码间隔要单独报告。

- [KV](../v2/engine/p60_kv.cuh) · [Window](../v2/engine/p60_prompt_window.cuh) · [Tiling](../v2/engine/p60_tiled_prompt.cuh). Tiling changes the scheduling of prefill. Incremental work must also track the exact consumed prefix. 分块预填改变工作编排，增量预填还须知道已消费到的前缀位置。
- [Hybrid checkpoint](../v2/engine/p60_hybrid_checkpoint.cuh) · [S01 selection](../lab/s01/state.py). A reusable state needs matching model, history, layout and generation across all pieces. Hybrid models include recurrent state beyond FP16 KV. 复用要核对模型、历史、布局和各片代次。混合模型还包含 KV 之外的递推状态。
- [S02 transfer](../lab/s02/transfer.cpp). The hook groups large uploads by backend buffer type. Correct transfers alone cannot establish equality to a separate mathematical reference. 传输钩子按后端缓冲类型整理大块上传。迁移正确仍须另做独立数学核对。

G01-R matched 16/16 same-partition pairs. At 262,144 positions, changing the partition changed logits at the first vote although the output IDs agreed for 162 steps. See [the evidence](../evidence/correctness.json). G01-R 同切分 16/16 内部对齐。改切分后第一票 logits 已变化，第 163 票才出现输出差异。不能外推任意切分等价。
