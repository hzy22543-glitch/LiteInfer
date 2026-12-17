#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-trace}
case "$mode" in trace|norm|up|toy|full|chain) ;; *) echo "模式可选 trace、norm、up、toy、full、chain" >&2; exit 2;; esac
run=${RUN:-$PWD/runs/repro}
model=${MODEL:-$PWD/models/Qwen2.5-1.5B-Instruct}/model.safetensors
python=${PYTHON:-python3}
input="$run/ref"
if [[ "$mode" == chain ]]; then input="${RESIDUAL_DIR:-$run/residual}/eager"; fi
mkdir -p "$run"
out=$(mktemp -d "$run/ffn.XXXXXX")
echo "本次目录 $out"
exec > >(tee "$out/check.log") 2>&1
if [[ "$mode" != trace ]]; then
    g++ -std=c++17 -O2 -Isrc -c src/io/safetensors.cpp -o "$out/io.o"
    nvcc -O2 -arch="${CUDA_ARCH:-sm_89}" -std=c++17 -Isrc -DLLMA_LINEAR_NO_MAIN -DLLMA_RMS_NO_MAIN -DLLMA_RESIDUAL_NO_MAIN \
        labs/rms_norm_test.cu labs/linear_practice.cu labs/residual_practice.cu labs/ffn_practice.cu \
        "$out/io.o" -lcublas -o "$out/ffn"
fi
"$python" -B -u labs/check_ffn.py "$mode" "$model" "$run/ref" "$input" "$out"
