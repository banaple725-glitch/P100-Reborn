# Build from a pinned source / 从固定源码构建

## R33 native / 原生专项

Use a separate directory. The input is the [P100-Reborn v1.1.0 release](https://github.com/banaple725-glitch/P100-Reborn/releases/tag/v1.1.0) with its verified `source/` present. The small upstream ZIP contains the patches and the manifest. Its `scripts/fetch-source.py` prepares that directory and needs network access for the upstream download. A previously prepared tree works offline. Use the fetch script from the unpacked base. For a previously downloaded pinned upstream tarball, pass its path with the option shown below. The base ZIP SHA-256 is `a0c19ae0e82772f49a0b577f4805e70997c85a22247914c711270a391dcd3d11`.

请另用目录。公开基包只带补丁和清单，需要先用基包的 `scripts/fetch-source.py` 准备 `source/`。首次下载上游源码需要联网。已有完整基线时，以下步骤全部可以离线执行。命令从本包根目录开始，示例假定基包在相邻目录。目标目录必须尚未创建。

From the research package root after unpacking the base ZIP in its parent directory, choose **one** preparation command. Skip both if the base already has verified source. 从研究包根目录执行下面两项中的一项。已有完整基线时跳过两项。

~~~sh
python -B ../P100-Reborn-v1.1.0/scripts/fetch-source.py
~~~

Offline with an existing pinned tarball / 已有固定上游压缩包时离线准备

~~~sh
python -B ../P100-Reborn-v1.1.0/scripts/fetch-source.py --archive ../llama.cpp-72a780e6a6b5e64aee96379f67765760003d7948.tar.gz
~~~

Now restore the native tree / 还原原生树

~~~sh
python -B scripts/restore_native.py ../P100-Reborn-v1.1.0 ../r33-source
~~~

The helper reads the pinned manifest, copies the 4,942 source inputs, applies [the delta](native/r28-to-r33-gap-map.patch) with Git and checks 4,976 outputs. The 52 entries in [sources.json](native/sources.json) include 18 replacements and 34 additions. A historical `.orig-r6` backup was outside the public baseline. The base tree remains untouched.

脚本核对基包清单和 4,942 个输入文件，复制后用 Git 应用差异，再校验 4,976 个结果。52 项中有 18 项替换、34 项新增。旧父包多出一份 `.orig-r6` 备份，公开基线未含该项。输入目录保持原样。

Linux reference commands follow the historical CMake switches. Use Python 3.12, Git, CMake, Ninja, a C++17 host compiler compatible with the toolkit, and the historical CUDA 12.6 target. The example uses GCC 13. It compiles an executable and does not launch a service.

下面按历史开关给出 Linux 构建命令。需要 Python 3.12、Git、CMake、Ninja、兼容的 C++17 编译器和支持 SM60 的 CUDA 12.6 工具链。示例使用 GCC 13。命令只构建程序。

~~~sh
cmake -S ../r33-source -B ../r33-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=60-real \
  -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" \
  -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++-13)" \
  -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_NO_PEER_COPY=ON \
  -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_GRAPHS=ON \
  -DLLAMA_BUILD_COMMIT=72a780e -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF
cmake --build ../r33-build --parallel 2 --target llama-server
~~~

[Recorded switches](native/environment.json) combine the inherited preset and ten variant flags. Treat them as data. Build-time graph support and runtime enablement are separate. Local library selection, routing plans and kernel tuning must be recreated for the new installation. Source identity alone cannot reproduce a historical binary.

[历史开关](native/environment.json)保留父版设置及十项变体开关，仅供查阅。编入图支持与实际启用分开判断。动态库选择、路由计划和选核必须按新环境重建。源码一致不足以推出二进制一致。

## V2 portable subset / V2 可移植子集

Keep `v2/engine` and `v2/backend` side by side. [CMake](v2/engine/CMakeLists.txt) requires 3.21+, C++17, CUDA 12.6, the driver API, CUDA runtime and cuBLAS. The Python path uses NumPy, regex and, for templates, Jinja2. The optional C++ codec needs matching llama headers and a shared library. The default codec uses Python.

保持两目录并列。需 CMake 3.21 以上、C++17、CUDA 12.6、驱动接口、运行时、cuBLAS 和 Python 依赖 NumPy、regex、Jinja2。默认使用 Python 分词路径，若启用可选 C++ 分词器，需配套 llama 头文件和共享库。

~~~sh
cmake -S v2/engine -B ../v2-build -DCMAKE_BUILD_TYPE=Release
cmake --build ../v2-build -j2
cmake --install ../v2-build --prefix "$PWD/../v2-install"
~~~

The source fetch, both base patches and R33 delta were exercised. The R33 step works offline. V2 has a separate CMake graph. See [the V2 scope](V2-SCOPE.md) for two headers excluded from installation. The CUDA builds have not been run in this review. Native and V2 require a compatible Linux environment, including the system interfaces used for memory placement. No checkpoints or acceleration libraries are included.

已执行上游获取、两份基线补丁和可离线运行的 R33 差异还原。V2 有独立的构建图，部分研究头文件仅随[源码](V2-SCOPE.md)保存。两个 CUDA 目标均需相应 Linux 接口和 CUDA 工具链。本轮未构建 CUDA 目标，包内没有权重或加速库。
