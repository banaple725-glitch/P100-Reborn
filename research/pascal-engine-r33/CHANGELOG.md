# Research snapshot changes / 研究快照变更

## Final pre-publication review / 公开前最终审核

- Linked the [R28–R33 milestones](R28-R33.md) and [negative results](NEGATIVE-RESULTS.md). 补充各次冻结记录、对照、失败路径及未晋级原因。
- Clarified the [shared implementation boundaries](THIRD-PARTY.md). 解释原生与独立执行器的共同来源。原补丁、V2、工具和历史计量数据均未改动。

## R33 review candidate 1 / R33 第一份冻结审核候选

- Pinned the native delta to public v1.1.0. Recovered 4,976 source files and checked the 52 overlay entries against the frozen source. 以公开基线还原原生树，52 项差异均与冻结源码对应。
- Kept the 197 V2 implementation and tool files unchanged. Separated entry points, installed helpers and source-only research. 保留 V2 原有字节，区别执行入口、安装接口和研究留存。
- Organized five technical topics. Retained CPU references and three S-series components. Replaced host-dependent probes with findings. 按五个专题串联研究，保留 CPU 对照和三份 S 系列源码。依赖原宿主的片段只保留结论。
- Restored selected lab files to their Git line endings. Removed absolute session timestamps from the derived records. Preserved elapsed times and source hashes. 恢复部分实验代码的 Git 原换行。去掉会话绝对时刻，保留相对计时与来源摘要。
- Added YaRN's original license and kept the historical Scream-P100 notice as plain text. 补齐 YaRN 原许可，按原字节保存 Scream-P100 声明为文本。
- Updated the recount to check the promotion role and record coverage and report S06 counters. 明确复算时的正式晋级身份、覆盖数量和 S06 计数。

No new GPU results, tags or license grant. 未新增 GPU 成绩、标签或项目授权。
