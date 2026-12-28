# Architecture / 架构

## Native R33 / 原生专项

One request owns the decode path. After a real prefix has been restored, the final 388 positions are evaluated. Each new token depends on recurrent state, sparse attention and the expert output of the preceding work. The runtime stages transfers through host memory. Changing the order of arrival must preserve the specified reduction and tie-breaking order.

一个请求占用解码路径。恢复真实前缀后再算 388 个位置。生成每一词都依赖递推状态、稀疏注意力和专家结果。跨卡数据先到主机再送往目标卡。允许先到先收，但归约顺序和并列规则仍受原实现约束。

| Boundary / 边界 | Source in the restored tree / 还原后的源码 | Responsibility / 作用 |
|---|---|---|
| Host / 主机 | `ggml/src/ggml-cuda/p60_thread_memory.hpp`, `p60_table_residency.hpp` in the same directory | Thread memory preference and page checks / 线程内存偏好与页驻留检查 |
| Work placement / 工作分配 | `ggml/src/ggml-cuda/p60_field_plan.cuh`, `p60_rank_page.cuh` | Layout and per-rank work / 布局与分片 |
| Fan-in / 回传 | `ggml/src/ggml-cuda/p60_hb_relay.cuh`, `p60_inbox_chain31.cuh` | Stage and receive results / 显式中转与收件 |
| Operator dispatch / 算子分派 | `ggml/src/ggml-cuda/ggml-cuda.cu` and `mmvf.cu` | Model- and shape-specific paths / 按模型与形状选择实现 |

## V2 / 独立执行器

[Model metadata](v2/backend/p60_model.py) and [descriptors](v2/backend/p60_descriptor.py) feed an adapter and a [plan](v2/engine/p60_plan.hpp). The [executor](v2/engine/p60_executor.cuh), [device submission](v2/engine/p60_device_issuers.cuh) and [runtime](v2/engine/p60_runtime.cuh) manage device work and host buffers. Native R33 and V2 have separate source and timing identities.

模型元数据与算子描述进入适配器和执行计划。执行器负责依赖，设备提交模块和运行时管理设备工作及主机缓冲。V2 与原生专项分开构建和计时。

Qwen4, a Qwen3.6 derivative and GPT-OSS-20B had real historical paths. Their tokenizers, tensor layouts, weight encodings, attention and termination conventions differ. Shared interfaces do not establish support for arbitrary models. Phase II residency research and G01-R state management are separate lines.

历史上实际运行过 Qwen4、Qwen3.6 衍生模型和 GPT-OSS-20B。三者的分词、张量布局、权重编码、注意力与终止方式仍有差别。共享接口只证明这些路径的覆盖范围。Phase II 的驻留研究与 G01-R 状态管理另行记录。


[Execution targets, optional headers and dependencies / 构建入口、可选头文件和依赖](V2-SCOPE.md)
