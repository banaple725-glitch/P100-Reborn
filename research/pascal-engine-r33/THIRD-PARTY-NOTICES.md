# Third-party notices / 第三方声明索引

The following files preserve existing notices. They apply to their respective upstream material. This index makes no license grant for the research additions. 以下为按原文保留的文件，各自适用于相应来源。本索引不为新增部分授予许可。

| Component / 组件 | Preserved text / 保留原文 | Scope / 范围 |
|---|---|---|
| P100-Reborn v1.1.0 and llama.cpp | [LICENSE](attribution/P100-Reborn/LICENSE) · [NOTICE](attribution/P100-Reborn/NOTICE) | Public base and ggml-derived material. 公开基线及其派生部分。 |
| qr0n and shinbunbun | [qr0n](attribution/P100-Reborn/third_party/qr0n.LICENSE) · [shinbunbun](attribution/P100-Reborn/third_party/shinbunbun.LICENSE) | Historical Pascal development references. 历史开发参考。 |
| Scream-P100 and Strata authors | [License](attribution/P100-Reborn/third_party/Scream-P100.LICENSE) · [Notice](attribution/P100-Reborn/third_party/Scream-P100.NOTICE.txt) | The text is unchanged. Interpret its paths in [the original tree](https://github.com/Megla123/Scream-P100/tree/30b2b8ef9d28c142988cacba395bcbb926a91959). 历史相对路径按上游目录解释，未打包整套引擎。 |
| nlohmann JSON | [License](attribution/P100-Reborn/third_party/nlohmann-json.LICENSE) | The base has its own vendored dependencies. 依赖随基线自行取得。 |
| YaRN | [License](attribution/YaRN/LICENSE) · [source attribution](https://github.com/jquesnelle/yarn/blob/995db5b575e75230b3384d658f8b944c9662f775/LICENSE) | The rotary-position code in [sparse kernels](v2/engine/p60_sparse_kernels.cuh) retains the existing attribution. 旋转位置编码路径保留原作者标注。 |

Keep the existing in-file notices and SPDX identifiers. The native delta includes context from the public base. The independent V2 path also shares implementations with the native line. No CUDA toolkit, checkpoint, original prompts or external reference model package is bundled. See [source and license boundaries](THIRD-PARTY.md).

请保留源码中的原许可文字和 SPDX 标识。原生补丁包含基线上下文，V2 也与原生路径共用部分实现。未打包 CUDA 工具链、模型、原题或第三方参考模型实现包。
