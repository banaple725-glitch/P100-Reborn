# Tesla P100 还没退场

**历史采购价每张 80 美元的显卡，也能运行现代 MoE 大模型。**

**10× NVIDIA Tesla P100｜Qwen4-35B-A3B｜完整 FP16｜实填 256K｜50.15 tok/s**

**零量化，零 P2P，零推测解码。**

[English](README.md) · [Русский](README_RU.md)

P100-Reborn 扩展了 llama.cpp，在十张 Pascal GPU 上以完整未量化 FP16 权重和 FP16 KV Cache 运行 35B MoE 模型，上下文实填 262,144 token。约 **80 美元**是历史单卡采购价，约 **800 美元**是十卡历史成本，整机另计，当前市价会变动。

## 快速开始

克隆指定版本，检查环境、构建冻结源码并准备模型。按[环境指南](docs/BUILD.md)安装缺失依赖。模型脚本校验 SHA-256，并支持断点续传。

```bash
git clone --branch v1.0.1 https://github.com/banaple725-glitch/P100-Reborn.git
cd P100-Reborn
bash scripts/check-env.sh
bash scripts/build.sh --frozen
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./source/gguf-py
bash scripts/prepare-model.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9
bash scripts/serve.sh --smoke models/Qwen4-35B-A3B-FP16.gguf slots
```

在第二个终端执行 `python3 benchmarks/scripts/smoke.py`。复现满上下文条件时，去掉 `--smoke` 重启，再运行合成基准。

```bash
python3 benchmarks/scripts/synthetic_256k.py
```

[详细步骤](docs/QUICKSTART.md) · [已有模型与磁盘要求](docs/REPRODUCIBILITY.md)

## 环境要求

Linux x86-64、兼容 Pascal 的 NVIDIA 驱动、支持 SM 6.0 的 CUDA Toolkit。参考构建采用 CUDA 12.6、GCC 13、CMake 3.28 和 Ninja，取源码需要 Python 3.12。正式测试为十张 P100，双路服务器采用不对称 3+1 DIMM 配置，PCIe 跨卡传输经宿主内存中转。[构建依赖](docs/BUILD.md) · [GPU 选择、内存与磁盘](docs/HARDWARE.md)

## 性能

| 正式长测 | 单路解码 tok/s |
| --- | ---: |
| Handover | 49.7897 |
| Capacity | 50.1792 |
| Drill | 50.1506 |
| 中位数 | **50.1506** |

三项均通过检索、完成标记和自然 EOS 检查。解码速度排除预填充和首 token 延迟。初版曾达到约 **23 tok/s**，无法确认当时的测试条件完全一致。[测速口径](docs/BENCHMARK.md) · [正式汇总](benchmarks/results/formal-r9-g.json)

## llama.cpp 改了什么

以 llama.cpp 提交 `72a780e6a6b5e64aee96379f67765760003d7948` 为底座，单一补丁冻结 `build-qwen4-r9-g`。GP100 向量化 FP16 GEMV 加速权重读取。MoE 融合保留专家归约顺序。八分片输出头和异步宿主中转改善跨卡调度。紧凑的 QSA 元数据减少长上下文的主机到设备流量。

[架构](docs/ARCHITECTURE.md) · [优化索引与迁移](docs/OPTIMIZATION_MAP.md) · [Agent 指南](AGENTS.md) · [发布说明](RELEASE_NOTES.md)

## 局限与路线图

历史 BF16 文件可从 ggml-org 的固定归档获取。冻结权重包含 558 个 FP16 和 324 个原生 FP32 张量。另行提供的公开检查点路线与合成基准尚未端到端验证。正式结果适用于本次硬件、模型和单路请求。

完整 FP16 是当前性能基线，仍有提速空间。均衡内存、量化和激进 MTP 属于后续研究。**100+ tok/s** 是 MTP 的挑战目标，MTP、量化和硬件升级的收益均未测量。[局限](docs/LIMITATIONS.md) · [路线图](docs/ROADMAP.md)

## 许可与贡献

发布补丁及上游引擎采用 MIT。另行获取的 Qwen 检查点采用 Apache-2.0。[许可证](LICENSE) · [署名](NOTICE) · [贡献指南](CONTRIBUTING.md)
