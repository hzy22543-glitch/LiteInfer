#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
model="${MODEL:-$PWD/models/Qwen2.5-1.5B-Instruct}/model.safetensors"
run="${RUN:-$PWD/runs/repro}"
ref="$run/ref/step0_embedding.bf16"
mkdir -p "$run"
out=$(mktemp -d "$run/io.XXXXXX")
echo "输出目录 $out"
exec > >(tee "$out/check.log") 2>&1
cuda=${CUDA_HOME:-/usr/local/cuda}
python=${PYTHON:-python3}
# 优先用系统头文件，本机也可复用 cuDNN 前端附带的单头文件。
includes=(-Isrc)
if [[ ! -f /usr/include/nlohmann/json.hpp ]]; then
    inc=$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    includes+=("-I$inc/include/cudnn_frontend/thirdparty")
fi
flags=(-std=c++17 -Wall -Wextra -O2)
# 只有退出码 1 才代表预期差异，拒绝把程序崩溃或 cmp 文件错误算作通过。
expect_one() {
    local rc=0
    "$@" || rc=$?
    echo "$1 exit=$rc (expected 1)"
    [[ $rc == 1 ]]
}
compare() {
    cmp "$1" "$2"
    echo "cmp 完全一致：$2"
    "$python" labs/compare.py "$1" "$2" --exact
}

# 0.2 先读正确行，再仅修改临时源码副本，保留正确二进制和输出。
g++ "${flags[@]}" labs/read_row.cpp -o "$out/read_row"
"$out/read_row" "$model" "$out/row.bf16"
head -c 3072 "$ref" > "$out/expected.bf16"
compare "$out/expected.bf16" "$out/row.bf16"
sed 's/2450056ULL/2453128ULL/' labs/read_row.cpp > "$out/wrong.cpp"
g++ "${flags[@]}" "$out/wrong.cpp" -o "$out/wrong"
"$out/wrong" "$model" "$out/786.bf16"
expect_one cmp "$out/expected.bf16" "$out/786.bf16"
expect_one "$python" labs/compare.py "$out/expected.bf16" "$out/786.bf16" --exact

# 0.3 这里只调用 CUDA Runtime 主机接口，无需编译 kernel。
bin="$out/embedding"
g++ "${flags[@]}" "${includes[@]}" -I"$cuda/include" src/io/safetensors.cpp labs/embedding.cpp \
    -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcudart -o "$bin"

# 只复制文件头，用稀疏文件保留逻辑大小。负面用例不会访问原始权重。
"$python" - "$model" "$out" <<'PY'
from pathlib import Path
import sys
model, out = map(Path, sys.argv[1:])
with model.open("rb") as src, (out/"fixture").open("wb") as dst:
    prefix = src.read(8)
    n = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or n > min(100_000_000, model.stat().st_size - 8):
        raise ValueError("invalid header length")
    dst.write(prefix + src.read(n))
    dst.truncate(model.stat().st_size)
(out/"truncated").write_bytes((128).to_bytes(8, "little") + b"{}")
PY
reject() {
    local reason=$1
    shift
    expect_one "$bin" "$@" 2>"$out/error.txt"
    grep -Fx "$reason" "$out/error.txt"
}
name=model.embed_tokens.weight
"$bin" "$out/fixture" "$name" 151935
reject "row out of range" "$out/fixture" "$name" 151936
reject "missing tensor: model.does_not_exist" "$out/fixture" model.does_not_exist 0
reject "header exceeds file" "$out/truncated" "$name" 0

# 两份输出分别与独立参考文件比较，避免仅验证拷贝自洽。
"$bin" "$model" "$out"
compare "$ref" "$out/step0_embedding.bf16"
compare "$ref" "$out/roundtrip.bf16"
