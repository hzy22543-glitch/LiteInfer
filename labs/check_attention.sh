#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-trace}
case "$mode" in trace|scores|toy|real|eager) ;; *) echo "模式可选 trace、scores、toy、real、eager" >&2; exit 2;; esac
run=${RUN:-$PWD/runs/repro}
kv=${KV_DIR:-$run/kv}
python=${PYTHON:-python3}
mkdir -p "$run"
out=$(mktemp -d "$run/attention.XXXXXX")
echo "本次目录 $out"
exec > >(tee "$out/check.log") 2>&1
if [[ "$mode" != toy ]]; then
    echo "KV 输入 $kv"
    [[ -f "$kv/step1_v_cache.bf16" ]] || { echo "请将 KV_DIR 指向 check_kv.sh real 的输出目录"; exit 1; }
fi
if [[ "$mode" != trace ]]; then
    nvcc -O2 -std=c++17 -arch="${CUDA_ARCH:-sm_89}" labs/attention_practice.cu -o "$out/attention"
fi
"$python" -B -u labs/check_attention.py "$mode" "$run/ref" "$kv" "$out"
