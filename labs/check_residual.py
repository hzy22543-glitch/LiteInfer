"""第 0 层 O 投影与残差验收。先对照同输入 CPU 结果，再观察模型参考误差。"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from compare import read_tensor

mode = sys.argv[1]
model, ref, out, eager_dir, real_dir = map(Path, sys.argv[2:])
H = 1536


def bf(x):
    u = np.asarray(x, dtype="<f4").view("<u4")
    return ((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000).view("<f4").astype(float)


def weight():
    with model.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= min(100_000_000, model.stat().st_size-8):
            raise ValueError("invalid header size")
        header = json.loads(f.read(n))
        key = "model.layers.0.self_attn.o_proj"
        meta = header[key + ".weight"]
        if meta["shape"] != [H, H] or meta["dtype"] != "BF16" or key + ".bias" in header:
            raise ValueError("unexpected o_proj")
        f.seek(8 + n + meta["data_offsets"][0])
        bits = np.fromfile(f, dtype="<u2", count=H*H)
    return (bits.astype("<u4") << 16).view("<f4").reshape(H, H).astype(float)


def load(folder, step, name):
    return read_tensor(folder / f"step{step}_{name}.bf16").reshape(5 if step == 0 else 1, H)


def trace(w):
    a = load(ref, 1, "attention")[0]
    parts = (a*w[0]).reshape(12, 128).sum(axis=1)
    print("Paris 第 0 个输出通道，CPU 用参考 Attention 逐头重算 Wo 第 0 行的点积")
    for h, value in enumerate(parts):
        print(f"  head {h:2}  d={128*h:4}..{128*h+127:4}  contribution={value:+.9f}")
    print(f"sum={parts.sum():.10g}  BF16={bf(parts.sum()):.10g}")
    for step in [0, 1]:
        x, norm, z, h = [load(ref, step, name) for name in ("embedding", "norm1", "o_proj", "residual")]
        np.testing.assert_array_equal(bf(x+z), h)
        wrong = bf(norm+z)
        print(f"step{step} [0,0] BF16({x[0,0]:.10g} + {z[0,0]:.10g}) = {h[0,0]:.10g}")
        print(f"  若误加 norm1，首元素为 {wrong[0,0]:.10g}，共有 {np.count_nonzero(wrong!=h)}/{x.size} 项不同")


def report(label, got, expected):
    diff = np.abs(got-expected)
    rel = np.linalg.norm(diff)/max(np.linalg.norm(expected), 1e-12)
    print(f"  {label} max_abs={diff.max():.8g} rel_l2={rel:.8g}")
    return diff.max(), rel


def validate(src, dest, step, w):
    status = subprocess.run([out/"residual", mode, model, ref, src, dest, str(step)])
    if status.returncode:
        sys.exit(status.returncode)
    x = load(ref, step, "embedding")
    print(f"step{step} T={len(x)}")
    zref = load(ref, step, "o_proj")
    if mode == "add":
        z = zref
    else:
        z = load(dest, step, "o_proj")
        cpu = bf(load(src, step, "attention") @ w.T)
        # 允许临界舍入。设定用于本机两组固定输入的检查线，另列模型误差。
        err, rel = report("o_proj vs CPU", z, cpu)
        if err > 0.01 or rel > 0.001:
            sys.exit("检查索引或投影 的输入、权重布局及 project 参数")
        report("o_proj vs 模型", z, zref)
    if mode != "proj":
        try:
            y = load(dest, step, "residual")
        except ValueError as exc:
            sys.exit(f"检查写入结果 是否写完所有输出元素。{exc}")
        cpu = bf(x+z)
        if not np.array_equal(cpu, y):
            r, d = np.argwhere(cpu!=y)[0]
            sys.exit(f"检查写入结果 (row,d)=({r},{d}) expected={cpu[r,d]} got={y[r,d]}")
        baseline = load(ref, step, "residual")
        if mode == "add":
            np.testing.assert_array_equal(y, baseline)
        print(f"  残差加法逐元素通过 n={y.size}")
        report("residual vs 模型", y, baseline)


w = None if mode == "add" else weight()
if mode == "trace":
    trace(w)
else:
    cases = [("ref", ref)]
    if mode == "chain":
        cases.extend([("eager", eager_dir), ("real", real_dir)])
    for label, src in cases:
        print(f"输入 {label}  {src}")
        dest = out / label
        dest.mkdir()
        for step in [0, 1]:
            validate(src, dest, step, w)
    print(f"{mode} PASS")
