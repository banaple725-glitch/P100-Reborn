# Correctness / 正确性

The frozen native result met the historical checks on its own terms. `144/144` refers to recorded checkpoint hits for `r33-gap-map`. The three tasks also met retrieval, completion and stopping requirements. These checks establish neither independent equality of every logit nor quality on arbitrary text.

原生冻结版符合当时规则。`r33-gap-map` 的 144/144 是原位点命中记录，三题另有检索、完成标记和自然停止要求。它们无法证明所有词表坐标都与独立实现一致，也无法代表任意文本质量。

## What was compared / 比较对象

1. **Replay / 重放** compares the same implementation, input, partition and state. It can preserve a shared error. 同一实现、输入、切分和状态可以稳定复现同一个错误。
2. **Greedy agreement / 首选一致** checks the maximum only. Two rows can choose the same token while differing at many coordinates. 只看最大值会漏掉大量坐标偏差。
3. **Elementwise agreement / 逐项一致** requires each vocabulary coordinate to satisfy the historical tolerance. In the supplied G01-R series the rule was `abs(float64(x) − ref) ≤ 0.02 + 0.01 × abs(ref)` with the radius evaluated in the reference dtype. One violating coordinate fails the row. 容差半径按参考数组类型计算，一处超限即判该行失败。

## Negative results retained / 保留反例

| Series / 系列 | Observation / 观测 | Scope / 限制 |
|---|---|---|
| S01–S03 | Independent or legacy checks showed failures even when the restore matched its own direct execution. 直接计算与恢复内部一致时仍有外部对照失败。 | No promotion / 均未晋级 |
| S04 MIX, S05 | 1/8 on the primary direct and restored comparisons. S05 fixed an observed repeatability issue. 原生直接和恢复各 1/8，S05 定位并修复了特定重复漂移。 | Determinism and accuracy differ / 确定性不代替精度 |
| S06 YN_DEFT_A | Legacy 4/8, fixed-order 8/8, extended 63/72, greedy 72/72. 旧轨 4/8，固定序原组 8/8，扩展 63/72，首选 72/72。 | Positions 29–32 have disjoint allowed intervals on some coordinates. 这四个位置存在两条参考无法同时满足的坐标。 |
| S-CLOSE | Across six builds, best extended result 64/72. 六份构建中的最佳扩展结果为 64/72。 | Preserve both references. No row mixing. 保留双轨，不跨构建拼通过行。 |
| G01-R | Direct, restore, recovery and reuse each scored 4/8, 8/8 and 63/72. At 4,096 and 32,768 inputs, primary independent first-four checks were 0/4. 四方式各自复现相同局限。 | At 32,768 a supplementary comparison had only one row. No independent full-length pass. 补充参考只有一行，长档没有完整通过证据。 |
| NF11 | Top choice 155/184. Every one of the 184 checked rows had an exceedance. 首选命中 155/184，全部 184 行均有坐标超限。 | The two retrieval runs remain research results. 两轮检索不构成生产资格。 |

[Evidence for S-CLOSE and G01-R](evidence/correctness.json) preserves row counts and the matched-history comparison. The 262,144-position split experiment had 162 equal outputs before the first different vote. Logits already differed at vote one. The two reference intervals are disjoint on some coordinates at positions 29–32. For S-CLOSE the script compares archived counters. It does not regenerate the reference arrays.

[复算数据](evidence/correctness.json)保留计数与同历史对照。262,144 输入改切分后，前 162 票相同，第 163 票分歧，第一票的 logits 已有差异。两条参考在第 29–32 位的部分坐标上容差区间不相交。S-CLOSE 从旧计数复算，未重新生成参考数组。
