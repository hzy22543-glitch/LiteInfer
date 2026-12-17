#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-inspect}
p=${2:-k}
case "$mode" in inspect|gemm|full) ;; *) echo "mode: inspect | gemm | full" >&2; exit 2;; esac
case "$p" in k|q|v) ;; *) echo "projection: k | q | v" >&2; exit 2;; esac
run=${RUN:-$PWD/runs/repro}
model=${MODEL:-$PWD/models/Qwen2.5-1.5B-Instruct}
python=${PYTHON:-python3}
mkdir -p "$run"
out=$(mktemp -d "$run/linear.XXXXXX")
echo "本次目录 $out"
exec > >(tee "$out/check.log") 2>&1
g++ -O2 -std=c++17 -Isrc -c src/io/safetensors.cpp -o "$out/io.o"
nvcc -O2 -arch="${CUDA_ARCH:-sm_89}" -std=c++17 -Isrc labs/linear_practice.cu "$out/io.o" -lcublas -o "$out/linear"
name="step0_${p}_proj.bf16"
file="$out/$name"
if [[ "$mode" == gemm ]]; then file="$out/before_bias_$name"; fi
"$out/linear" "$model/model.safetensors" "$run/ref/step0_norm1.bf16" "$p" "$mode" "$file"
if [[ "$mode" == full ]]; then
    "$python" labs/compare.py "$run/ref/$name" "$file"
fi
