# Five research topics / 五个研究专题

Each topic starts from a technical question, identifies its implementation and describes what the evidence supports. 每个专题给出问题、源码入口和证据适用范围。

| Topic / 专题 | Question / 问题 | Lineage / 继承关系 |
|---|---|---|
| [Pascal computation / 原生计算](topics/01-sm60.md) | Which values are shared inside a warp? 哪些值可以在 warp 内共享？ | FP16 prototypes → R14/R15 → R31 panels |
| [Multi-GPU scheduling / 多卡调度](topics/02-scheduling.md) | Which return stalls the next operation? 哪份回包挡住下一步？ | R28 rank packing → R30 receiving → R32 submission → R33 residency |
| [Long context / 长上下文](topics/03-context.md) | Which state can a later request reuse? 什么状态可以复用？ | Native prefix → S01/S02 → later replay studies |
| [Performance engineering / 性能工程](topics/04-measurement.md) | How is a paired result promoted? 同场对照怎样决定晋级？ | Client intervals → task qualification → R33 control |
| [Numerical correctness / 数值正确性](topics/05-numerics.md) | How can greedy selection agree while a row fails? 为什么首选一致仍会失败？ | CPU oracles → fixed order → S06 and G01-R counterexamples |

The project contribution is the implementation and measured combination of techniques for these inputs. Warp reductions, host staging, graphs, NUMA placement and differential testing are established methods. Related implementations share code. The [native delta](native/r28-to-r33-gap-map.patch) is the only native variant here. V2 is a separate execution path.

本项目的贡献集中在这些输入条件下的实现、组合与测量。warp 归约、主机中转、图执行、NUMA 放置和差分核验已有通用方法。原生只发布一条拟议差异，V2 另有执行入口。版本归属见[研究历程](RESEARCH-HISTORY.md)和[来源](THIRD-PARTY.md)。
