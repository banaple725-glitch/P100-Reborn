# Reproduce the arithmetic / 离线复算

Use Python 3.12 from this package root. `scripts/recount.py` uses the standard library. It reads only the files in this package. Use a copy of unmodified files.

在包根目录用 Python 3.12 执行。复算脚本只用标准库，读取本包内的记录。

~~~sh
python -B scripts/recount.py
python -B lab/prototypes/attention_reference.py
python -B lab/benchmarks/test_trace_budget.py
~~~

The first command checks 197 V2 source hashes plus the native patch, then derives 115 arm medians from 59 sessions. In 12 rows from the two pivotal R33 sessions it also divides the number of token intervals by elapsed time. Other rows start from the recorded per-task rates. The next two commands exercise historical CPU references with synthetic inputs.

首条命令核对 197 个 V2 文件和原生补丁，再用 59 场的逐题速度算出 115 个三题中位数。两场关键 R33 配对的 12 行还保留了首末到达时刻，可独立重算速度。其他行从历史逐题速度开始。后两条运行旧 CPU 对照，输入为合成数据。

## CPU-only metadata entry point / 仅 CPU 的元数据入口

~~~sh
python -B v2/engine/pascal_adapter.py --help
~~~

This checks argument parsing and the local descriptor imports. To produce a real descriptor, supply compatible model metadata. No model data are shipped. 该命令只检查参数入口与本地描述模块导入。生成真实描述还要有合法取得的模型元数据。

## Optional CPU reference tests / 可选 CPU 参考测试

The following worked with Node.js 22.23.2. The final test needs `Float16Array`. On a runtime where it is enabled by default, omit the flag. Node.js 22.23.2 下最后一项须显式启用 `Float16Array`。原生提供该接口的环境可去掉此选项。

~~~sh
node lab/benchmarks/join_bounds.test.mjs
node lab/benchmarks/join_tail.test.mjs
node lab/benchmarks/v2_greedy_oracle.test.mjs
node lab/mxfp4/gpt_oss_swiglu.test.mjs
node lab/mxfp4/sink_attention.test.mjs
node --js-float16array lab/mxfp4/mxfp4_fp16.test.mjs
~~~

## Interpreting a successful recount / 复算的范围

[Native data](evidence/native.json) preserve the original arms and selected short brackets. `unlabelled` means the compact source did not name that control. [Other runs](evidence/other-runs.json) use distinct timing windows. [Numerical data](evidence/correctness.json) contain exceedance counts and comparison flags, without prompts or logits. Original-record digests identify the private input files used for extraction. They do not make those files public or authenticate them independently.

[原生记录](evidence/native.json)保留两臂和部分短测。`unlabelled` 表示精简原件未标明对照名。[其他实验](evidence/other-runs.json)使用各自的时间窗。[数值记录](evidence/correctness.json)保留超限坐标数和比较结果，不带原文或 logits。源摘要用于私有原件追溯，无法单凭摘要公开重建原件。

Hardware reproduction requires legally obtained original weights, matching tokenizer and conversion, fresh KV and plans bound to them, original tasks and timing protocol, and suitable P100 hardware. Replacing any of these changes the experiment. No public one-command benchmark is claimed.

硬件复现还需要合法取得原版权重、匹配的分词与转换、重新生成并绑定的 KV 和计划、原任务、计时规程与对应的 P100。更换其中任一条件要另立实验。本包不提供一键重现历史整机成绩的能力。
