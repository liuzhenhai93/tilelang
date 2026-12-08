# MLU590 容器内 TileLang 环境依赖处理与编译安装指南

本文档记录在 MLU590 训练/开发容器（Python 3.12 + `torch_mlu` + `gcc-toolset-12` + `neuware`）中从源码编译并安装 `tilelang` 时遇到的依赖冲突、构建参数与目录同步陷阱，以及可复现的标准操作流程。

---

## 1. 关键依赖与冲突根因

### 1.1 版本矩阵（实测通过）

| 组件 | 要求 / 约束 | 本次环境实测版本 | 说明 |
| --- | --- | --- | --- |
| Python | `>=3.10` | `3.12.12` | `/root/conda/bin/python3` |
| C++ 编译器 | C++17 | GCC 12 (`/opt/rh/gcc-toolset-12`) | 与 PyTorch/conda 环境一致 |
| `cmake` / `ninja` | `cmake>=3.26.1` | `cmake 4.4.5`, `ninja 1.13.0` | Ninja 配合多核加速编译 |
| `cython` | `>=3.1.0` | `3.3.1` | 编译 cython wrapper 扩展 |
| `scikit-build-core` | PEP 517 后端 | `1.1.2` | `pyproject.toml` 构建后端 |
| `patchelf` | `>=0.17.2` | `0.19.3.0` | 调整动态库依赖 |
| `z3-solver` | `>=4.13.0,<4.15.5` | `4.15.4.0` | `USE_PYPI_Z3=ON` 使用其自带 `libz3.so` |
| `numpy` | 保持环境原有版本 | `1.26.4` | 安装/降级其他包时避免误升到 2.x |
| `ml-dtypes` | `>=0.5.1` 且兼容 `numpy 1.26.4` | **`0.5.4`** | 不可用 `0.7.0`（见下） |
| `apache-tvm-ffi` | `>=0.1.11,<0.1.13` | **`0.1.12`** | 不可用 `0.1.16`（见下） |
| `cloudpickle` | 运行时依赖 | `3.1.2` | 已预装 |

---

### 1.2 四类典型问题与处理方式

#### 问题 1：`ml-dtypes` 与 `numpy 1.26.4` 的 C-API 冲突
* **现象**：容器预装 `numpy==1.26.4`（C-API `0x11`），但同时存在 `ml-dtypes==0.7.0`（基于 NumPy 2.0 C-API `0x12` 编译），导入 `tvm_ffi` 或 `xgrammar` 时崩溃：
  ```text
  RuntimeError: module was compiled against NumPy C-API version 0x12 (NumPy 2.0) but the running NumPy has C-API version 0x11.
  ```
* **原因**：`ml-dtypes>=0.6` 强制依赖 `numpy>=2.0.0`。
* **处理**：
  * 使用 `--no-deps` 将 `ml-dtypes` 固定为 `0.5.4`（兼容 `numpy 1.26.4`，且满足 `pyproject.toml` 中 `ml-dtypes>=0.5.1`）：
    ```bash
    pip install --no-deps ml-dtypes==0.5.4
    ```
  * 安装其余编译依赖时一律加 `--no-deps`，防止 pip 连带把 `numpy` 升级到 `2.x` 破坏镜像原有包环境。

#### 问题 2：`apache-tvm-ffi` 版本过高导致 `tl.SwizzleMode` 注册报错
* **现象**：编译与安装 `tilelang` 均成功，但 `import tilelang` 时报错：
  ```text
  File ".../tilelang/layout/swizzle_mode.py", line 12, in <module>
    class SwizzleMode(Enum, type_key="tl.SwizzleMode"):
  RuntimeError: 'tl.SwizzleMode' has no enum at string index 'NONE'
  ```
* **原因**：
  * 仓库内 `3rdparty/tvm/3rdparty/tvm-ffi` 的版本为 `0.1.11`，`pyproject.toml` 明确约束 `apache-tvm-ffi>=0.1.11,<0.1.13`。
  * 容器内 `xgrammar 0.2.8` 只声明了 `apache-tvm-ffi>=0.1.11`（无上限），导致镜像默认装了 `0.1.16`，其 `Enum` / `EnumDef` ABI 与内嵌版本不兼容。
  * 安装后的 `libtilelang.so` / `libtvm_compiler.so` 通过 RPATH `$ORIGIN/../../tvm_ffi/lib` 加载 Python 侧 `apache-tvm-ffi` 的 `libtvm_ffi.so`。
* **处理**：强制安装 `apache-tvm-ffi==0.1.12`（同样满足 `xgrammar` 的 `>=0.1.11`）：
  ```bash
  pip install --no-deps --force-reinstall "apache-tvm-ffi==0.1.12"
  ```

#### 问题 3：`USE_ASCEND=ON` 与 MLU 运行时双注册 `device_api.ext_dev`
* **现象**：`import tilelang` 在 `dlopen` `libtilelang.so` 时直接中止：
  ```text
  RuntimeError: Global Function `device_api.ext_dev` is already registered, possible causes:
  - Two GlobalDef().def registrations for the same function
  ```
* **原因**：
  * `cmake/BackendOptions.cmake` 在 Linux 下默认启用 `USE_ROCM=ON` 和 `USE_ASCEND=ON`。
  * `src/mlu/runtime/mlu_module.cc` 与 `src/ascend/runtime/ascend_device_api.cc` 均会注册全局函数 `"device_api.ext_dev"`。
* **处理**：编译时显式传入 **`USE_ASCEND=OFF`**（同时 `USE_CUDA=OFF`）。`src/ascend/CMakeLists.txt` 仍会保留 `TILE_LANG_ASCEND_ALWAYS_SRCS`（`target_utils.cc`、`ir.cc`、`ascend_layouts.cc`），因此 `import tilelang` 不会缺符号，同时跳过 `ascend_device_api.cc` 的冲突注册。

#### 问题 4：`lsyncd` `delete=false` 残留旧文件与 CephFS 编译耗时
* **现象**：
  * `ceph_sync.conf` 中 `delete=false`，本地已删除的文件会留在远端 CephFS。
  * `CMakeLists.txt` 通过 `file(GLOB TILE_LANG_SRCS src/*.cc ...)` 收集 `src/` 根目录下所有 `.cc`，若远端 CephFS 残留旧的 `src/target_mlu.cc`，会被重新编入导致符号/配置冲突；残留的 `tilelang/mlu/language.py` 与 `tilelang/mlu/torch_stream.py` 也会污染 `tilelang/mlu` 包。
  * 直接在 CephFS 上对包含大量小文件（`3rdparty/tvm`、`cutlass`）的目录运行 CMake/Ninja，元数据开销极大。
* **处理**：将远端 CephFS 源码复制到容器本地 `/tmp/tilelang_src` 后再剔除上述残留文件并编译，同时可避开 `build/` 污染同步目录。

> **补充（`libstdc++.so.6`）**：本次使用 `/opt/rh/gcc-toolset-12` 编译，产物仅依赖 `GLIBCXX <= 3.4.21`，系统自带 `/usr/lib64/libstdc++.so.6.0.25` 可直接加载。若切换其它工具链或运行在更旧基础镜像中遇到 `GLIBCXX_3.4.26 not found`，可按 `dist/install_tilelang.sh` 从 `/root/conda/lib/libstdc++.so.6.0.34` 覆盖 `/usr/lib64/libstdc++.so.6`。

---

## 2. 标准编译与安装流程

> 以下所有命令在**远程 MLU 容器**内执行。本地代码需先通过 `lsyncd`（`ceph_sync.conf`）同步至 CephFS（如 `/mnt/shenzhen2cephfs/mm-base-vision/hessianliu/tilelang`）。

### 第一步：修正环境与安装构建依赖（`--no-deps`）

```bash
# 1) 修复 ml-dtypes 与 numpy 1.26.4 的 C-API 冲突
pip install --no-deps ml-dtypes==0.5.4

# 2) 锁定与内嵌 tvm-ffi 兼容的 apache-tvm-ffi 版本
pip install --no-deps --force-reinstall "apache-tvm-ffi==0.1.12"

# 3) 安装构建期依赖（加 --no-deps 避免升级 numpy）
pip install --no-deps "cython>=3.1.0" scikit-build-core "z3-solver>=4.13.0,<4.15.5" "patchelf>=0.17.2"
```

### 第二步：准备干净的本地构建目录 `/tmp/tilelang_src`

```bash
SRC=/mnt/shenzhen2cephfs/mm-base-vision/hessianliu/tilelang
DST=/tmp/tilelang_src

rm -rf "$DST" && mkdir -p "$DST"
rsync -a \
  --exclude='.git' --exclude='build' --exclude='dist' --exclude='__pycache__' \
  --exclude='*.cnperf-rep' --exclude='scratch_probe' --exclude='.scratch' \
  --exclude='_splice_pass.py' --exclude='.change_user.sh.swp' \
  --exclude='src/target_mlu.cc' \
  --exclude='tilelang/mlu/torch_stream.py' \
  --exclude='tilelang/mlu/language.py' \
  "$SRC/" "$DST/"
```

### 第三步：编译 Wheel 并安装

```bash
cd /tmp/tilelang_src
rm -rf build /tmp/tilelang_dist && mkdir -p /tmp/tilelang_dist

CMAKE_GENERATOR=Ninja \
CMAKE_BUILD_PARALLEL_LEVEL=96 \
USE_CUDA=OFF \
USE_ASCEND=OFF \
pip wheel --no-deps --no-build-isolation -v -w /tmp/tilelang_dist .

pip install --no-deps --force-reinstall /tmp/tilelang_dist/tilelang-*.whl

# 可选：将 wheel 备份回 CephFS dist 目录，便于同环境其他 pod 快速安装
cp /tmp/tilelang_dist/tilelang-*.whl "$SRC/dist/"
```

### 第四步：验收检查

```bash
# 1) 基础导入与 SwizzleMode / JIT / MLU 模块校验
python3 -c "
import tilelang, tilelang.layout.swizzle_mode, tilelang.jit, tilelang.mlu, xgrammar
print('tilelang:', tilelang.__version__, tilelang.__file__)
"

# 2) MLU590 编译与硬件执行回归
python3 /tmp/tilelang_src/examples/mlu/example_vecadd.py --no-bench
python3 /tmp/tilelang_src/examples/mlu/example_gemm.py
```

---

## 3. 常见报错速查

| 报错关键词 | 根因 | 解决命令 / 参数 |
| --- | --- | --- |
| `compiled against NumPy C-API version 0x12 ... has C-API version 0x11` | `ml-dtypes 0.7.0` 与 `numpy 1.26.4` 不匹配 | `pip install --no-deps ml-dtypes==0.5.4` |
| `'tl.SwizzleMode' has no enum at string index 'NONE'` | `apache-tvm-ffi` 版本过高（如 `0.1.16`） | `pip install --no-deps --force-reinstall "apache-tvm-ffi==0.1.12"` |
| `Global Function 'device_api.ext_dev' is already registered` | 同时编入了 Ascend 与 MLU runtime | 编译前设 `USE_ASCEND=OFF` 并清理 `build/` 重编 |
| `Duplicate config option key: 'kind'` 或 `src/target_mlu.cc` 编译报错 | `lsyncd delete=false` 导致 CephFS 残留旧源码 | 清理远端残留文件或复制到 `/tmp` 后排除编译 |
| `CUTLASS is not installed or found in the expected path` | 顶层 `3rdparty/cutlass` 未检出（MLU 不依赖） | 无害 warning，可忽略 |
