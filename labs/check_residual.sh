#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-trace}
case "$mode" in trace|proj|add|chain) ;; *) echo "模式可选 trace、proj、add、chain" >&2; exit 2;; esac
run=${RUN:-$PWD/runs/repro}
model=${MODEL:-$PWD/models/Qwen2.5-1.5B-Instruct}/model.safetensors
python=${PYTHON:-python3}
mkdir -p "$run"
out=$(mktemp -d "$run/residual.XXXXXX")
echo "本次目录 $out"
exec > >(tee "$out/check.log") 2>&1
if [[ "$mode" != trace ]]; then
    g++ -O2 -std=c++17 -Isrc -c src/io/safetensors.cpp -o "$out/io.o"
    nvcc -O2 -arch="${CUDA_ARCH:-sm_89}" -std=c++17 -Isrc -DLLMA_LINEAR_NO_MAIN \
        labs/linear_practice.cu labs/residual_practice.cu "$out/io.o" -lcublas -o "$out/residual"
fi
"$python" -B -u labs/check_residual.py "$mode" "$model" "$run/ref" "$out" \
    "${EAGER_DIR:-$run/eager}" "${REAL_DIR:-$run/real}"
