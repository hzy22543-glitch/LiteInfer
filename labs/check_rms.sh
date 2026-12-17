#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=${RUN:-$PWD/runs/repro}
model=${MODEL:-$PWD/models/Qwen2.5-1.5B-Instruct}
mkdir -p "$run"
out=$(mktemp -d "$run/rms.XXXXXX")
echo "本次目录 $out"
exec > >(tee "$out/check.log") 2>&1
g++ -O2 -std=c++17 -Isrc -c src/io/safetensors.cpp -o "$out/io.o"
nvcc -O2 -std=c++17 -arch="${CUDA_ARCH:-sm_89}" -Isrc labs/rms_norm_test.cu "$out/io.o" -o "$out/rms"
for h in 127 1536 1537; do "$out/rms" --synthetic "$h"; done
"$out/rms" "$model/model.safetensors" "$run/ref/step0_embedding.bf16" "$out/step0_norm1.bf16"
"${PYTHON:-python3}" labs/compare.py "$run/ref/step0_norm1.bf16" "$out/step0_norm1.bf16" --exact
