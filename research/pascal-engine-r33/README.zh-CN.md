# Pascal Engine R33 研究快照

[English](README.md) · [五个技术专题](OPTIMIZATIONS.md) · [历史成绩](BENCHMARKS.md) · [正确性](CORRECTNESS.md) · [局限](LIMITATIONS.md)

[R28 至 R33 的逐次晋级](R28-R33.md) · [未能推广的结果](NEGATIVE-RESULTS.md)

这份研究快照展示了十张 P100 在没有 GPU 直连的环境中怎样分工，以及怎样判断一次优化究竟减少了多少等待。**R33 原生代码是依赖 P100-Reborn v1.1.0 的可还原增量。** CPU 复算和部分算子对照可以单独运行。这里没有完整模型、私有服务或原始测试题。

## 先在 CPU 上复算

解压研究包并进入含本文件的目录。安装 Python 3.12 后执行

~~~sh
python -B scripts/recount.py
~~~

脚本核对补丁与 V2 源码摘要，复算 59 组会话的 115 个三题中位数，并从其中两场配对的 12 行首末时刻重算生成速率。[离线复算](REPRODUCE.md)还列出原项目已有的 Python 和 Node.js 测试。复算通过只说明保留的记录在这些检查中相符。

## 还原代码和理解结果

1. 依照[构建说明](BUILD.md)取得公开 v1.1.0 包，准备其固定的上游源码。再用本包的 52 项差异还原 4,976 个文件。已有完整基线时不需要联网。无需访问私有仓库。
2. 从[架构](ARCHITECTURE.md)和[技术专题](OPTIMIZATIONS.md)阅读原生改动。独立 V2 源码为 `r33-portfolio-bf`，参见[组件边界](V2-SCOPE.md)。[研究片段](lab/README.md)各有独立用途。
3. 查阅[逐题数据](evidence/native.json)、[历史演变](RESEARCH-HISTORY.md)和[失败案例](CORRECTNESS.md)。本次审核没有在 P100 上重跑模型，也没有完成 CUDA 编译。

## 如何引用 99.502561 tok/s

原生 `r33-gap-map` 的正式成绩为三题中位 **99.502561 tok/s**。原版 Qwen4-35B-A3B 使用 FP16 权重与 FP16 KV，十张 Tesla P100 PCIe 16 GB，应用时钟 715/1189 MHz，单请求原生逐 Token 解码。数据通过 CPU 显式中转，不走 P2P 或 NVLink，不使用 MTP 或推测解码。

每题 262,144 个实填位置中恢复 261,756 个，重算 388 个。速度按首末输出的到达间隔计算，不含首词等待、快照装载和从零预填。Round 33 后续同一构建在 11 个对照中只有一次达到 100，最高 **100.248694** 只作历史参考。原位点命中 144/144，不能据此推断独立全词表验算通过。

[来源与许可范围](THIRD-PARTY.md) · [第三方声明](THIRD-PARTY-NOTICES.md) · [变更记录](CHANGELOG.md)

此快照为审核稿，未对新增代码、文档或数据授予新许可。原有文件的许可声明继续适用。
