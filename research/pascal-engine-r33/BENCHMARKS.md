# Historical generation rates / 历史生成速度

**Promoted R33 median / R33 晋级中位 99.502561 tok/s**

The native series below used the original Qwen4 checkpoint on ten Tesla P100 PCIe 16 GB cards, FP16 weights and KV, nominal 715/1189 MHz application clocks, single-request native token generation and explicit host staging. No GPU P2P, NVLink transfer, MTP or speculation was used on this path. Application settings do not fix every instantaneous clock.

以下原生系列按历史记载使用原版 Qwen4、十张 Tesla P100 PCIe 16 GB、FP16 权重与 KV、715/1189 MHz 应用时钟、单请求原生逐词及显式 CPU 中转。该路径不使用 GPU P2P、NVLink 传输、MTP 或推测解码。应用时钟与瞬时频率分开看待。

Each trial restored 261,756 real positions and recomputed 388 for a total of 262,144. The client measured `(output tokens − 1) / (last arrival − first arrival)`. The table uses medians across three tasks, with retrieval, completion marker, natural EOS and no truncation. It excludes time to first token.

每题恢复 261,756 个真实位置并重算 388 个，共 262,144。客户端用输出间隔数除以首末到达时间差。三题都要求检索正确、完成标记、自然 EOS 且无截断。中位数不含首词等待。

| Round and role / 轮次与角色 | Build / 构建 | handover | capacity | drill | Median / 中位 |
|---|---|---:|---:|---:|---:|
| R28 frozen / 冻结 | rank-packs | 85.821512 | 85.319266 | 85.635364 | 85.635364 |
| R29 specialized / 专项 | keys-and-shards | 86.290569 | 85.641428 | 85.494337 | 85.641428 |
| R29 dispatch / 统一入口 | p60-base | 85.034907 | 85.669119 | 86.175216 | 85.669119 |
| R30 frozen / 冻结 | window-resident-hc | 93.614712 | 93.313337 | 92.570380 | 93.313337 |
| R31 frozen / 冻结 | r31-shared-panel | 95.194582 | 95.255352 | 95.713153 | 95.255352 |
| R32 frozen / 冻结 | r32-last-main | 96.374739 | 97.321021 | 96.091058 | 96.374739 |
| R33 frozen / 晋级 | r33-gap-map | 98.908750 | 99.502561 | 99.607523 | **99.502561** |
| R33 later control / 后续对照 | r33-gap-map | 100.248694 | 100.425594 | 100.226163 | 100.248694 |
| R33 paired trial / 同场未晋级 | r33-map-rowcast | 100.335195 | 99.942013 | 97.456495 | 99.942013 |

[Source rows](evidence/native.json) use `session=r33-map-rowcast` for the final two lines. Within Round 33, across 11 gap-map control medians, the range was 95.589531–100.248694, median 97.878153. Just one reached 100. The winning control cannot promote the other arm. R29 dispatch chose the same specialization. Its small difference is not evidence of a software gain.

[逐题数据](evidence/native.json)最后两行同属 `r33-map-rowcast` 会话。仅统计 Round 33，gap-map 的 11 个对照中位数介于 95.589531 和 100.248694 之间，中央值 97.878153，只有一次过百。只有候选超过同场对照和旧纪录才可晋级。R29 分派绑定同一特化，两次小差异不足以归因于软件提速。

## Separate windows / 另列的时间窗

- V2 `aw-path` on `r33-limbs-aw` measured **97.415233** in its greedy window. The shipped V2 source is `r33-portfolio-bf`. 独立执行器最佳成绩与包内最终源码分开保留。
- Six-card NF11 measured 92.836017 and 92.433554 visible tokens/s after full input processing. With EOS the rates were 92.828500 and 92.432758. Neither measured a warm full-prefix restore. 六卡两次都重新计算完整输入，使用引擎到达时刻。数学未过。
- Four-card mn102 versus un20 medians were 36.939196 and 35.738347 over ten observations each. The observed change was −3.251%. The earlier large speedup did not repeat. 四卡各十次的复测未支持早期大幅提速主张。

[Other timing data](evidence/other-runs.json) · [Numerical scope](CORRECTNESS.md).
