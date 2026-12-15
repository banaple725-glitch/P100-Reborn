# P100-Reborn · Pascal Extreme Inference Engine

[English](README.md) · [Русский](README_RU.md) · [编译与部署](docs/QUICKSTART.md) · [测试口径](docs/BENCHMARK.md) · [源码索引](docs/OPTIMIZATION_MAP.md)

**10 张 NVIDIA Tesla P100 PCIe 运行 Qwen4-35B-A3B，单用户正式生成速度中位数为 85.635364 tok/s。** 三项长测每项实填 262,144 个输入 token，整题平均生成速度都超过 85 tok/s。相对 R27 的 72.324346 tok/s，累计提高 **18.40%**。

本项目基于 llama.cpp，针对 Pascal SM 6.0 优化。每步自回归生成一个 token，使用完整未量化的 FP16 权重和 FP16 KV，原生 FP32 张量及各算子的累加精度保持不变。跨卡数据显式经过 CPU 锁页或映射内存。未使用 P2P、NVLink、PXA、MTP 或推测解码。

## Round 28 正式成绩

| 长测 | 生成 token 数 | 生成速度（tok/s） | 同场对照（tok/s） | 最慢连续 128 token（tok/s） |
| --- | ---: | ---: | ---: | ---: |
| 交接 Handover | 2,830 | 85.821512 | 84.632696 | 83.174050 |
| 容量规划 Capacity | 3,132 | 85.319266 | 84.573138 | 82.873323 |
| 演练 Drill | 3,177 | 85.635364 | 84.797246 | 83.160335 |
| **中位数** | | **85.635364** | **84.632696** | |

每题恢复 261,756 个缓存位置，再计算 388 个位置。三题均通过检索和完成标记检查，自然结束，无截断。计时从首个携带 token 的流式事件开始，不计预填充和首 token 等待。中位速度折合每步 **11.677419 毫秒**，单卡采样峰值显存 **14,922 MiB**。

末次版本比同场对照快 1.002668 tok/s。两组应用时钟同为显存 715 MHz、核心 1,189 MHz，正式版自然升到 1,328 MHz 的采样占比更高，生成长度也有差别。成绩未做时钟修正，不能把全部增幅归因于代码。部分连续 128 token 窗口低于 85 tok/s。[时钟与测量口径](docs/BENCHMARK.md) · [已知限制](docs/LIMITATIONS.md)

![R24 至 R28 共 34 次正式晋级的生成速度中位数](benchmarks/history.svg)

[34 个正式里程碑](benchmarks/results/history.csv) · [72 组长测对照](benchmarks/results/r28-comparisons.csv) · [最终数据](benchmarks/results/formal-r28.json)

## 编译、部署与复现

唯一发布基线为 `build-qwen4-r24-r28-rank-packs`。[两段补丁](patches/README.md)按顺序应用到固定上游，重建 4,942 个文件。模型需另行获取。实测环境为 Ubuntu 24.04、CUDA 12.6、GCC 13、CMake 3.28、Ninja 1.11。安装 Git、Python 3.12 及 venv、curl、numactl 和兼容驱动。默认模型准备流程建议预留约 334 GB 磁盘空间。

```bash
git clone --branch v1.1.0 https://github.com/banaple725-glitch/P100-Reborn.git
cd P100-Reborn
bash scripts/check-env.sh
bash scripts/build.sh --frozen
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./source/gguf-py
bash scripts/prepare-model.sh
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7,8,9,0
numactl --cpunodebind=0 bash scripts/serve.sh models/Qwen4-35B-A3B-FP16.gguf slots
```

按本机拓扑调整卡序与 CPU 节点。服务仅监听本机。就绪后，在另一个终端进入仓库，运行 `python3 benchmarks/scripts/synthetic_256k.py`。程序用公开合成文本复现缓存、检索和计时流程。正式语料与快照未公开，合成任务的生成长度和速度会有差异。

## 每个 token 怎样计算

- **注意力**由四个线程束共用查询。每个真实列都参与打分。128 个计数桶定位临界段，再用完整 FP32 有序键及原始列号精排。边界不可靠时回退到完整基数选择。
- **专家计算**保留实际路由选出的 8 个动态专家和共享专家。三个辅助分区经 CPU 锁页内存交付结果，主卡按原顺序合并。
- **执行器**把独立投影和分段传输交叠执行，复用单卡 CUDA 图。V2 只覆盖部分流程，主图调度、八片词表投票和下一 token 的外层控制仍由主机参与。

[核心架构](docs/ARCHITECTURE.md) · [SM60 优化](docs/OPTIMIZATION.md) · [硬件](docs/HARDWARE.md) · [构建](docs/BUILD.md) · [模型与精度](docs/REPRODUCIBILITY.md)

## 许可与来源

[MIT 许可证](LICENSE) · [上游贡献](NOTICE) · [第三方依赖和技术来源](third_party/README.md) · [发布说明](RELEASE_NOTES.md)
