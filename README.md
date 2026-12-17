# LiteInfer

**用 CUDA 和 cuBLAS 实现 Qwen2.5-1.5B-Instruct 的 BF16 单请求推理。** 从 Safetensors 权重文件和 token ID 出发，跑通 28 层解码器、连续 KV Cache 与四步贪心生成。PyTorch 只负责导出参考结果与交叉验证。

[实验报告](docs/report.md) · [六页 PDF](docs/report.pdf) · [实测数据](results/README.md) · [推理入口](labs/model_practice.cu) · [复现脚本](scripts/reproduce.sh)

```text
输入      The capital of France is
续写       Paris. The capital
预测 ID   12095 → 13 → 576 → 6722
缓存长度   5 → 6 → 7 → 8
```

## 实验一 · 结果

以下结果来自一次全新目录的完整运行，使用 RTX 4080 Laptop GPU、CUDA 12.8 和 BF16 eager 参考。

| 检验项 | 观察 | 证据 |
|---|---|---|
| 第 0 层数值定位 | 调整 QKV 偏置与 RoPE 的舍入后，step 2 的层输出相对 L2 误差从 0.211719 降至 0 | [14 个检查点](results/data/layer.csv) |
| 固定回放与自由生成 | 四步预测全部匹配参考。自由生成的最大单步相对 L2 误差为 0.021733 | [逐步排名与误差](results/data/generation.csv) |
| 全量 6 与增量 5+1 | 均预测句号，末行 logits 相对 L2 误差为 0.014728 | [原始输出](results/generation.txt) |
| 边界输入 | 6 组全量、5 组增量通过。缓存填满后拒绝第 18 个位置 | [扩展验证](results/smoke.txt) |

长度 17 的输入在参考、全量和增量路径中均有并列最高分，三个并列集合不同。各自按最小 ID 选出 279。详情见[扩展数据表](results/data/smoke.csv)。

## 前向路径

```mermaid
flowchart LR
    A["Token IDs"] --> B["Embedding"]
    B --> C["Decoder × 28"]
    C --> D["末行 RMSNorm"]
    D --> E["共享词表投影"]
    E --> F["Argmax"]
    F -->|"下一步输入"| A
    C <-->|"每层独立读写"| K["KV Cache"]
```

一次前向中，28 层使用同一段绝对位置。最后一层完成后才更新请求长度。预填充的第 5 行预测 Paris，第一次解码再将 Paris 写到位置 5。

## 快速复现

### 1. 准备环境

需要 Linux 或 WSL 2、支持 BF16 的 NVIDIA GPU、可用驱动、CUDA Toolkit（含 nvcc 与 cuBLAS）和 GCC。以下命令在仓库根目录执行。实测环境用 Python 3.12、PyTorch 2.13.0+cu132 和系统 CUDA Toolkit 12.8。已有可用的 CUDA PyTorch 环境时可直接安装 [Python 依赖](requirements.txt)。

```bash
git clone https://github.com/hzy22543-glitch/LiteInfer.git
cd LiteInfer
sudo apt-get install -y g++ nlohmann-json3-dev python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
nvcc --version
```

### 2. 指定模型

将 `MODEL` 设为包含 `config.json`、分词器和单文件 `model.safetensors` 的目录。已有模型可跳过下载。下方使用本次测试的 [Qwen 权重版本](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)。

```bash
export MODEL="$PWD/models/Qwen2.5-1.5B-Instruct"
hf download Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir "$MODEL"
sha256sum "$MODEL/model.safetensors"
```

实测权重 SHA-256 为 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`。固定偏移的读行负例依赖这份文件的具体布局。

### 3. 执行测试

```bash
export CUDA_ARCH=sm_89   # 其他 GPU 改为对应架构
unset RUN                # 每次自动创建独立目录
bash scripts/reproduce.sh quick
```

`quick` 先导出四步 PyTorch 参考，再检查单层交接、完整预填充、固定回放、贪心生成和 5+1 对拍。要复现实验报告全部数据，可直接执行下面这组命令。

```bash
export RUN="$(mktemp -d)"
bash scripts/reproduce.sh full
python scripts/summarize.py "$RUN" "$RUN/tables"
cat "$RUN/tables/generation.csv"
```

完整运行会额外编译和执行算子、三种精度路径和容量 17 的扩展测试。终端末行应显示 `PASS full`。保留原始输出后，可直接对两份分数重新计算误差。

```bash
python labs/compare.py "$RUN/model/replay/six.f32" "$RUN/model/replay/logits_1.f32"
python labs/trace_head.py "$RUN/ref" --step 1 --head 0
```

- 每次复现使用新的 `RUN`，避免覆盖旧实验或混入旧参考。`logs/` 是本轮终端记录，`ref/` 是参考张量，`model/`、`layer/`、`smoke/` 指向本轮产物。
- 默认 CUDA 安装路径为 `/usr/local/cuda`。其他路径需设置 `CUDA_HOME`，并将其 `bin` 加入 PATH。可用 `PYTHON` 指定解释器。
- 若显存不足，先检查 `nvidia-smi`。测试需要在单卡加载完整模型。原生程序和 Python 参考串行运行。

## 源码索引

| 模块 | 入口 |
|---|---|
| 权重与输入 | [Safetensors 映射](src/io/safetensors.cpp) · [Embedding](labs/embedding.cpp) |
| 归一化与投影 | [RMSNorm](labs/rms_norm_test.cu) · [cuBLAS 线性层](labs/linear_practice.cu) |
| 注意力 | [RoPE](labs/rope_practice.cu) · [KV 写入](labs/kv_practice.cu) · [GQA](labs/attention_practice.cu) |
| 残差与前馈 | [输出投影和残差](labs/residual_practice.cu) · [SwiGLU](labs/ffn_practice.cu) |
| 单层与整模 | [单层](labs/layer_practice.cu) · [模型](labs/model_practice.cu) · [请求状态](labs/model_support.cuh) |
| 对照与复核 | [参考导出](labs/reference.py) · [单层检查](labs/check_layer.py) · [生成检查](labs/check_model.py) · [扩展测试](labs/check_smoke.py) |

## 范围

当前发布聚焦实验一。默认序列容量为 8，扩展测试通过编译选项切换为 17。输入、层数和形状针对本模型固定，当前未测吞吐量、延迟或长上下文表现。模型权重需自行获取，仓库保留源代码、复现脚本、报告和体积较小的验证记录。
