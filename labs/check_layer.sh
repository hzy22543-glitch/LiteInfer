#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-trace}
case "$mode" in trace|qkv|attn|full|replay|compare) ;; *) echo "模式可选 trace、qkv、attn、full、replay、compare" >&2; exit 2;; esac
run=${RUN:-$PWD/runs/repro}
model=${MODEL:-$PWD/models/Qwen2.5-1.5B-Instruct}/model.safetensors
python=${PYTHON:-python3}
mkdir -p "$run"
out=$(mktemp -d "$run/layer.XXXXXX")
echo "本次目录 $out"
exec > >(tee "$out/check.log") 2>&1
if [[ "$mode" != trace ]]; then
    # 只编译旧练习的算子部分，避免重复定义 main 和 check。
    flags=(-O2 -std=c++17 -arch="${CUDA_ARCH:-sm_89}" -Isrc -DLLMA_LAYER_OPS_ONLY -DLLMA_RMS_NO_MAIN -DLLMA_LINEAR_NO_MAIN -DLLMA_RESIDUAL_NO_MAIN)
    g++ -O2 -std=c++17 -Isrc -c src/io/safetensors.cpp -o "$out/io.o"
    nvcc "${flags[@]}" labs/{rms_norm_test,linear_practice,rope_practice,kv_practice,attention_practice,residual_practice,ffn_practice,layer_practice}.cu \
        "$out/io.o" -lcublas -o "$out/layer"
fi
"$python" -B -u labs/check_layer.py "$mode" "$model" "$run/ref" "$out"
