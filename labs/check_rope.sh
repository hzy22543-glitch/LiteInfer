#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-index}
case "$mode" in index|toy|real) ;; *) echo "模式可选 index、toy、real" >&2; exit 2;; esac
run=${RUN:-$PWD/runs/repro}
mkdir -p "$run"
out=$(mktemp -d "$run/rope.XXXXXX")
echo "本次目录 $out"
exec > >(tee "$out/check.log") 2>&1
nvcc -O2 -std=c++17 -arch="${CUDA_ARCH:-sm_89}" labs/rope_practice.cu -o "$out/rope"
"$out/rope" "$mode" "$run/ref" "$out"
