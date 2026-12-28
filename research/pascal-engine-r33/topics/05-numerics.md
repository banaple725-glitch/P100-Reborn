# Numerical correctness / 数值正确性

[Topic guide / 目录](../OPTIMIZATIONS.md) · [Original decisions / 原始裁定](../CORRECTNESS.md)

A top choice compares the winning token. An elementwise test inspects every vocabulary coordinate under a common history. A restore test can reproduce the same implementation error twice. Each has a different scope.

首选比较只检查获胜词元。逐项核对需要在相同历史下比较全词表每个坐标。恢复测试也可能稳定重现同一实现的错误。三者回答的问题不同。

- [Attention oracle](../lab/prototypes/attention_reference.py) compares merging normalized slices with a direct CPU calculation. It uses synthetic inputs. 该 CPU 参考用合成输入比较分片合并与直接计算。
- [S05](../lab/s05/ordered.cpp) fixes the accumulation order in selected CPU routines. A reproducible order does not prove that the chosen reference is exact. 固定部分 CPU 算术顺序可定位漂移，不能证明参考本身绝对正确。
- [S and G records](../evidence/correctness.json) preserve failure counts. S06 matched 72/72 greedy choices but only 63/72 extended rows. The best of six S-CLOSE builds reached 64/72. Never assemble passing rows across builds. S06 首选全部一致，扩展只通过 63 行。六份构建中最佳也只有 64 行，不合并不同构建的通过行。

For reference value `r` the historical pointwise radius was `0.02 + 0.01 × abs(r)`, with the original rounding convention. If two reference intervals are disjoint, no number satisfies both. Some coordinates at positions 29–32 had this property. The public counters document the conflict. Raw logits and private histories are excluded.

按原舍入规则，参考值 r 的逐项允许半径为 0.02 加上绝对值的 1%。两条参考的允许区间不相交时，同一个结果无法同时通过。第 29–32 位有此类坐标。计数可查，原始 logits 和私有历史不在包内。
