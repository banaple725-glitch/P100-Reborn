# V2 scope / 独立执行器的可用范围

The [197-file identity](v2/identity.json) refers to the final r33-portfolio-bf source set. It is distinct from native R33. The earlier r33-limbs-aw timing cannot be assigned to this portfolio. V2 is a source research component. The original weights, model state, tuning tables and execution plans are not supplied.

197 份实现及工具文件对应最终组合 r33-portfolio-bf。它与原生 R33 使用不同执行路径，不借用较早的 r33-limbs-aw 最佳数值。该组件保留源码，不带原始模型、状态、标定表和计划。

## Entry points / 入口

- [CMake](v2/engine/CMakeLists.txt) declares p60_component, p60_examples, p60_hc, p60_tensor and the SM60/61 router cubins. The optional p60_codec needs an external llama library. 构建目标覆盖有限组件及两种路由目标，不能据此声称在所有 Pascal 设备通过测试。
- [Template](v2/engine/pascal-moe.in) loads installed Python modules. [Adapter](v2/engine/pascal_adapter.py) can show its command syntax directly from source. Model operations need trusted external metadata or weights. 安装后的入口按布局导入模块。查看适配器参数不需要权重，实际模型操作有额外输入要求。

## Files outside the explicit entry graph / 未从显式入口追到的文件

A static walk of literal includes and Python imports from those seven entries found the following files outside the walk. A header may be used separately. This observation alone says nothing about prior tests or runtime selection.

从四个主程序、路由源、可选分词器和安装脚本共七个入口，沿显式头文件与 Python 导入关系追溯。下列文件未在该图中出现。头文件仍可供外部使用，不能据此判定历史运行覆盖。

| File / 文件 | Distribution / 随附方式 | 具体用途 / Role |
|---|---|---|
| [p60_arrival_group.cuh](v2/engine/p60_arrival_group.cuh) | Installed header / 安装头文件 | 把到达事件成组入队，作为可选调度接口 |
| [p60_block_norm.cuh](v2/engine/p60_block_norm.cuh) | Installed header / 安装头文件 | 对块内归一化支路的调度合法性做约束 |
| [p60_context.cuh](v2/engine/p60_context.cuh) | Installed header / 安装头文件 | 为 CUDA 上下文相关函数提供显式装载路径 |
| [p60_hc_program.cuh](v2/engine/p60_hc_program.cuh) | Source only / 仅源码 | 保存同设备 HC 生产者与消费者的图捕获研究，原 CMake 明确不安装 |
| [p60_independent_pair.cuh](v2/engine/p60_independent_pair.cuh) | Installed header / 安装头文件 | 描述独立任务先并行再汇合的约束 |
| [p60_locality.hpp](v2/engine/p60_locality.hpp) | Installed header / 安装头文件 | 描述主机页的局部性偏好，不保证 NUMA 提速 |
| [p60_open_pair.cuh](v2/engine/p60_open_pair.cuh) | Installed header / 安装头文件 | 给并行任务对建立分叉路径 |
| [p60_panel_stripes.cuh](v2/engine/p60_panel_stripes.cuh) | Installed header / 安装头文件 | 定义 2048 宽度的面板条带重排 |
| [p60_plan_replay.cuh](v2/engine/p60_plan_replay.cuh) | Installed header / 安装头文件 | 按绑定条件判断图是否可以再次提交 |
| [p60_producer_fence.cuh](v2/engine/p60_producer_fence.cuh) | Installed header / 安装头文件 | 用事件连接多个生产者和缓冲区再用 |
| [p60_rank_line.cuh](v2/engine/p60_rank_line.cuh) | Installed header / 安装头文件 | 提供逐行排名的研究入口 |
| [p60_read_pages.hpp](v2/engine/p60_read_pages.hpp) | Installed header / 安装头文件 | 为输入表预先触及需要的内存页 |
| [p60_readout_prefetch.cuh](v2/engine/p60_readout_prefetch.cuh) | Installed header / 安装头文件 | 准备输出端的预取操作 |
| [p60_replay_pool.cuh](v2/engine/p60_replay_pool.cuh) | Installed header / 安装头文件 | 在多组绑定间管理图重放对象 |
| [p60_resident_input.hpp](v2/engine/p60_resident_input.hpp) | Installed header / 安装头文件 | 附接驻留输入并约束其生存期 |
| [p60_sector_cache.cuh](v2/engine/p60_sector_cache.cuh) | Source only / 仅源码 | 记录额外索引加速结构及释放路径，原 CMake 明确不安装 |
| [p60_table_residency.hpp](v2/engine/p60_table_residency.hpp) | Installed header / 安装头文件 | 主机表的页驻留检查，保留独立调用条件 |
| [pascal_bank_order.py](v2/engine/pascal_bank_order.py) | Installed helper / 安装辅助 | 用路由行相关性作物理存储顺序估计 |
