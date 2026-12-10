# Tesla P100 还没退场

**历史采购价每张 80 美元的显卡，也能运行现代 MoE 大模型。**

**10× NVIDIA Tesla P100｜Qwen4-35B-A3B｜完整 FP16｜实填 256K｜50.15 tok/s**

**零量化，零 P2P，零推测解码。**

[English](README.md) · [Русский](README_RU.md) · [快速开始](docs/QUICKSTART.md)

十张 Tesla P100 运行 Qwen4-35B-A3B，使用完整未量化权重和 FP16 KV Cache，上下文实填 262,144 token。约 80 美元是历史单卡采购价，约 800 美元是十卡历史采购成本，整机另计。当前市价会变动。

| 正式长测 | 解码 tok/s |
| --- | ---: |
| Handover | 49.7897 |
| Capacity | 50.1792 |
| Drill | 50.1506 |
| 中位数 | **50.1506** |

三项均通过检索和完成标记检查，并自然结束。初版曾测得约 23 tok/s，历史记录不足以确认口径完全一致。

双路平台采用不对称 3+1 DIMM 配置，跨卡数据经 PCIe 和宿主锁页内存中转。内存带宽与 NUMA 布局可能影响速度，硬件调整和量化收益尚未测量。MTP 的 100+ tok/s 仍是[研究目标](docs/ROADMAP.md)。

发布包提供冻结补丁、独立构建和启动脚本、合成 256K 测试及正式指标。[实装优化](docs/OPTIMIZATION.md) · [测试口径](docs/BENCHMARK.md) · [权重来源与复现边界](docs/REPRODUCIBILITY.md) · [许可与致谢](NOTICE)
