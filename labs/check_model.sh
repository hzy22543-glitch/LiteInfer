#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-trace}
case "$mode" in trace|one|prefill|replay|greedy|all|smoke) ;; *) echo "可选 trace、one、prefill、replay、greedy、all、smoke" >&2; exit 2;; esac
run=${RUN:-$PWD/runs/repro}
model=${MODEL:-$PWD/models/Qwen2.5-1.5B-Instruct}/model.safetensors
python=${PYTHON:-python3}
mkdir -p "$run"
out=$(mktemp -d "$run/model.XXXXXX")
echo "本次目录 $out"
exec > >(tee "$out/check.log") 2>&1
if [[ "$mode" != trace ]]; then
    flags=(-O2 -std=c++17 -arch="${CUDA_ARCH:-sm_89}" -Isrc -DLLMA_LAYER_OPS_ONLY -DLLMA_RMS_NO_MAIN -DLLMA_LINEAR_NO_MAIN -DLLMA_RESIDUAL_NO_MAIN -DLLMA_MODEL_NO_MAIN)
    if [[ "$mode" == smoke ]]; then flags+=(-DLLMA_SMOKE); fi
    g++ -O2 -std=c++17 -Isrc -c src/io/safetensors.cpp -o "$out/io.o"
    nvcc "${flags[@]}" labs/{rms_norm_test,linear_practice,rope_practice,kv_practice,attention_practice,residual_practice,ffn_practice,layer_practice,model_practice}.cu \
        "$out/io.o" -lcublas -o "$out/model"
fi
if [[ "$mode" == smoke ]]; then
    exec "$python" -B -u labs/check_smoke.py "$model" "$out"
fi
"$python" -B -u labs/check_model.py "$mode" "$model" "$run/ref" "$out"
