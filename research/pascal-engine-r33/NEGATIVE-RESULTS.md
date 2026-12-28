# What did not generalize / 未能推广的结果

[Research history / 研究历史](RESEARCH-HISTORY.md) · [Numerical checks / 数值核对](CORRECTNESS.md) · [Measurements / 计量](BENCHMARKS.md)

These historical decisions are specific to their test conditions. A failed candidate can still show where an execution plan is sensitive. 原失败裁定按当时的实现、输入与对照保留。下表是技术摘要，复核原题和原始张量需要另有权限的材料。

## Timing and execution / 性能与执行

| Trial / 实验 | Observed limitation / 观察 | Consequence / 处置 |
|---|---|---|
| R10 | Two paths matched bitwise but the indexer encountered an illegal memory access. 两条路径逐位通过，索引器出现非法访存。 | Kept R09. 先定位越界。 |
| R11 | Splitting the output head added transfers and device memory. Both short trials lagged the paired baseline. 分行后增加拷贝和显存占用。 | No promotion despite 5,822 diagnostic checks. 诊断通过不能替代整机收益。 |
| R20 | The host bridge change reached 54.0656 against 54.7350 tok/s for R19 in the same session. 主机中转流水未超过同场基线。 | Retained R19. 保留原依赖关系。 |
| R21 | The 56.2487 tok/s join screen fell between 55.0287 and 56.4868. The right control reversed the impression from the left. 只看左侧会误判。 | Screening only. 未晋级。 |

## State and arithmetic / 状态与数学

| Case | Evidence and decision / 依据与原判 |
|---|---|
| S-D1 | Reordering instructions to raise cache hits changed semantics. Two variants scored 24/36 each against 26/36 for native. 移动提示位置影响语义和抗干扰表现，不迁移。 |
| S-D2 | Cold slots could replay short examples. Lifecycle, storage and integrity requirements remained unresolved. 短槽重放可行，尚无足够依据让磁盘冷槽进入正式运行路径。 |
| S-D3 | Global FP32 substitution in S03a scored 0/8 on the legacy reference and regressed by 1.49%. A slower reference can aid diagnosis. 全局加宽没有同时解决精度和速度问题。 |
| S-D4 | Fixing experts reduced one exceedance count from 14,014 to 3,268 but left 1,795 at layer 33. 强行固定路由改变了待验证的行为，仅保留定位方法。 |
| S-D5 | A wider path removed a layer-zero set difference that reappeared at layer one. Eighteen microkernel groups showed no speed advantage for compensation. 全面加宽及补偿累加未成为默认。 |
| Phase II | A matched prefix could still diverge on the fourth greedy prediction. In a Qwen4 comparison eight matching choices coexisted with 1,063,534 coordinate exceedances. 同源对照和首选命中不能替代独立全词表检查。 |
| G01-R | A changed partition produced a different first logit row while the selected IDs agreed for 162 steps. 改变切分，首行分数已有差异，第 163 票才分叉。保留架构限定通过、数学及生产晋级未通过的原判。 |

The historical 144/144 checkpoints on the promoted native R33 do not settle these separate questions. The S series, G series and independent V2 paths did not inherit that score. 原生 R33 晋级结果仅覆盖原条件，未扩大到这些研究版本。
