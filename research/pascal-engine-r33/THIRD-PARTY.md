# Sources and terms / 第三方来源与条款

[Notice index / 声明索引](THIRD-PARTY-NOTICES.md)

This draft makes no project-wide license grant. Existing terms and attributions stay with their original components. The rights to distribute new work and integration changes must be cleared before publication.

草案不授予全项目许可证。已有声明仅随各自组件保留。新增工作与集成改动的公开授权仍须确认。

| Component / 组件 | Origin and use / 来源与用途 | Treatment / 处理 |
|---|---|---|
| Native base / 原生基线 | [P100-Reborn v1.1.0](https://github.com/banaple725-glitch/P100-Reborn/releases/tag/v1.1.0), [llama.cpp at 72a780e](https://github.com/ggml-org/llama.cpp/tree/72a780e6a6b5e64aee96379f67765760003d7948) | Keep the [ggml MIT notice](attribution/P100-Reborn/LICENSE) and [original attribution](attribution/P100-Reborn/NOTICE). Apply the delta locally. 保留原署名，基础树另取。 |
| Pascal references / Pascal 参考 | [qr0n](https://github.com/qr0n/p100-llama-cpp/tree/dc5c644c45f35167edfa041110f8c9bd75404b34), [shinbunbun](https://github.com/shinbunbun/llama-cpp-pascal-patches/tree/1a54d61b201afb5dff9f5c3d4c834066f69f6009), [Scream-P100](https://github.com/Megla123/Scream-P100/tree/30b2b8ef9d28c142988cacba395bcbb926a91959) | Historical notices are in [third_party](attribution/P100-Reborn/third_party/). See the [verbatim notice](attribution/P100-Reborn/third_party/Scream-P100.NOTICE.txt). The original notice may refer to files present only upstream. No standalone external engine. 历史链接按上游目录解释，不含整套第三方引擎。 |
| V2 | `p60_rank_core.cuh` and `p60_sparse_kernels.cuh` retain ggml notices. The latter retains the [YaRN attribution](attribution/YaRN/LICENSE). `p60_mxfp4.cuh` identifies its prior reference. | Preserve embedded text and source history. 保留内部许可与参考来源，未将局部声明扩大到整个引擎。 |
| GPT-OSS semantics / 算子语义 | [Reference model](https://github.com/openai/gpt-oss/blob/277020131d524f06bed5f66b694a92ed7f6e5224/gpt_oss/torch/model.py), [weight layout](https://github.com/openai/gpt-oss/blob/277020131d524f06bed5f66b694a92ed7f6e5224/gpt_oss/torch/weights.py) | Existing local JavaScript oracles carry MIT identifiers. No upstream model or weights redistributed. 离线参考保留原文件 MIT 标识，不分发上游模型。 |
| Build and runtime / 构建与运行 | CUDA Toolkit, driver, cuBLAS, GCC, Ninja, CMake, Git, Python, Node.js, NumPy, regex, Jinja2 | Install separately under their own terms. Optional historical C++ codec needs matching llama headers and library. 依赖自行取得，按原条款使用。 |
| Model files and data / 数据 | Historical experiments used separately acquired models. | No model, tokenizer data, task text, traces with private content, or KV state is provided. 权重、词表数据、题文、含隐私的轨迹及 KV 均不分发。 |

The [MIT terms](https://opensource.org/license/mit) permit changes and redistribution subject to their notice requirements. Delivering a patch does not waive the rights of contributors or remove restrictions on other material. The unmodified historical notices in `attribution/` describe their own releases.

MIT 条款允许按要求保留声明后修改和再分发。补丁形式不能替代贡献者授权或消除其他材料的限制。`attribution/` 中的历史声明仅描述各自原发布版本。

## Where implementations overlap / 共同实现边界

The native patch contains 18 edits and 34 additions against the public source tree. Retain the original notices for upstream code and the prior release. This project claims no separate rights to those components. The new research changes require an explicit decision by the rights holders.

原生差异以公开基线为参照，有 18 个修改路径和 34 个新增路径。路径新增无法证明全部内容由项目独创。已有版权和许可通知跟随各自组件，新增工作等待权利人决定。

Several V2 headers contain sections shared with the public baseline or with the native research line. The R14 kernel, table residency, scan table, thread memory and arithmetic tree headers match their final native counterparts byte for byte. They remain in V2 because that source package has its own file layout. Count each shared technique once.

V2 的 p60_r14.cuh、p60_table_residency.hpp、p60_scan_table.hpp、p60_thread_memory.hpp 和 p60_trees.cuh 与还原后的原生对应文件逐字节一致。为保留 V2 原有源码布局，各自保留路径。同一实现不重复计算贡献。

Keep the ggml notices in p60_rank_core.cuh and p60_sparse_kernels.cuh, the YaRN attribution and the original SPDX identifiers on the lab and MXFP4 files. The source package contains no external GPT-OSS model implementation. Upstream requirements remain independent of any future license for new work.

保留排名、稀疏内核、YaRN 与已有 SPDX 声明。GPT-OSS 参考只用于解释算子语义。上游条款独立适用。
