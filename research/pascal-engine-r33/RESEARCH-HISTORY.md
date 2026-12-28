# Research history / 研究历程

This is a retrospective. No synthetic commits or new measurements have been inserted. 原裁定按阶段保留，未补造历史提交或成绩。

| Period / 阶段 | Development / 研究内容 | Decision / 原裁定 |
|---|---|---|
| R01–02 | Early projection and submission evidence lacks unambiguous round attribution. 前驱记录无法唯一归到这两轮。 | Unresolved / 编号缺证 |
| R03–05 | Gate fusion, index pooling and host prefetch. 门控融合、索引均值与主机预取。 | Promoted in their original contexts / 各按当时条件晋级 |
| R06–09 | Rebuilt base, HC trials, expert vectors and prefix sampling reuse. 重建、HC 对照、专家向量化、前缀与采样复用。 | R06–07 engineering bases, R08–09 promoted / 前两项工程基线，后两轮晋级 |
| R10–13 | Narrow GEMV, projection split, dependency waits, ownership search. 窄矩阵、投影分行、设备等待与归属搜索。 | No promotion / 未晋级 |
| R14–19 | Projection and recurrent fusion, receiver reduction, HC, expert tiling, GDN replay. 投影与递推融合、接收卡归并、HC、专家分块、图重放。 | Promoted under changing conditions / 分别晋级，条件有变化 |
| R20–21 | Host bridge pipeline and output join. 主机桥接与输出合并。 | No promotion / 未晋级 |
| R22–27 | Regional queries, residency, KV projection, direct stores, staging pages and five-bridge. 区域查询、驻留、KV 投影、直写、页槽及多阶段中转。 | Historical promotions / 历史晋级 |
| R28–29 | Rank packing, shard keys, unified dispatch. 分包、分片与统一入口。 | Keep the dispatcher separate / 分派与独立专项分列 |
| R30–33 | Staggered receive, shared panels, worker submission order, host page handling. 错开收件、共享面板、提前提交与主机缺页处理。 | [Three-task results / 三题结果](BENCHMARKS.md) |
| V2 and Phase II / 独立引擎 | Shared adapters, resident experts, eviction and cost-based placement. 适配、驻留、清退和成本选卡。 | mn102 engineering baseline. un20 and nf16 stayed in research. 工程基线与研究版均有数值风险。 |
| S01–06 and S-CLOSE | Request invalidation, transfer, two levels of state, interruption, determinism, independent references. 请求失效、迁移、分层、中断、确定性与独立参考。 | No replacement for R33 / 六轮均未取代 R33 |
| G01, G01-R | One writer and one slot, pause, recover, reuse, offline replay. 单写者、单槽、暂停、恢复、复用与离线重放。 | Limited architecture evidence. Math and production gates failed. 最小架构闭环有证据，数学和生产未过。 |
| Resource studies / 少卡 | Five to seven cards, separate NF11 and native layouts. 五至七卡，NF11 与原生路径分列。 | Retrieval or placement on a given case does not qualify a general deployment. 单项检索或布局成功不代表通用部署获批。 |

The P100 optimization pool grouped overlapping variants by bottleneck. Its 2,431 indexed rows are historical evidence, not a count of inventions. 优化池按瓶颈组织，同一技术可多次出现。2,431 行历史索引不能换算为独立创新数。


The selected S sources cover S01, S02 and S05. S03, S04, S06 and G01-R are represented by findings and selected counters. No full historical run tree is included. 本包只选 S01、S02、S05 的实现。S03、S04、S06、G01-R 以研究结论及部分计数保留，不带完整运行目录。
