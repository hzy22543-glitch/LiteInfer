"""第 0 层 FFN 分段验收。分开报告同输入 CPU 误差与模型参考误差。"""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from compare import read_tensor

mode = sys.argv[1]
model, ref, src, out = map(Path, sys.argv[2:])
H, F = 1536, 8960


def bits(x):
    u = np.asarray(x, dtype="<f4").view("<u4")
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype("<u2")


def bf(x):
    return (bits(x).astype("<u4") << 16).view("<f4").astype(float)


def read(folder, step, key):
    width = F if key in ("gate_proj", "up_proj", "swiglu") else H
    return read_tensor(folder / f"step{step}_{key}.bf16").reshape(1 if step else 5, width)


def trace():
    print("第 0 层 Paris，下面各张量显示第 0 列。矩阵乘使用整行特征。")
    for key in ("residual", "norm2", "gate_proj", "up_proj", "swiglu", "down_proj", "block"):
        x = read(ref, 1, key)
        print(f"{key:12} shape={str(x.shape):11} first={x[0,0]:.10g}")
    for step in (0, 1):
        g, u, y = [read(ref, step, k) for k in ("gate_proj", "up_proj", "swiglu")]
        a = g / (1+np.exp(-g))
        print(f"step{step} 单独重算 SwiGLU 共 {y.size} 项")
        print("  仅最后转 BF16，差异数", np.count_nonzero(bf(a*u) != y))
        print("  SiLU 后也转 BF16，差异数", np.count_nonzero(bf(bf(a)*u) != y))


def launch(stage, step):
    status = subprocess.run([out/"ffn", stage, model, src, out, str(step)])
    if status.returncode:
        sys.exit(status.returncode)


def toy():
    g = bf(np.linspace(-5, 5, 257))
    u = bf(np.linspace(2, -3, 257))
    g[:2], u[:2] = [0, -1], [5, 2]
    bits(g).tofile(out/"toy_gate.bf16")
    bits(u).tofile(out/"toy_up.bf16")
    launch("toy", 0)
    try:
        y = read_tensor(out/"toy_swiglu.bf16")
    except ValueError as e:
        sys.exit(f"检查 SwiGLU 是否写完所有元素。{e}")
    expected = bf(bf(g / (1+np.exp(-g))) * u)
    np.testing.assert_array_equal(y, expected)
    print(f"toy PASS n=257，前两项 {y[0]}、{y[1]}")


def weight(name):
    with model.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= min(100_000_000, model.stat().st_size-8):
            raise ValueError("invalid header")
        meta = json.loads(f.read(n))["model.layers.0."+name+".weight"]
        start, end = meta["data_offsets"]
        if meta["dtype"] != "BF16" or not 0 <= start < end <= model.stat().st_size-8-n:
            raise ValueError(name)
        f.seek(8+n+start)
        data = np.fromfile(f, "<u2", (end-start)//2)
        return (data.astype("<u4") << 16).view("<f4").reshape(meta["shape"]).astype(float)


def verify(step, name, cpu):
    got = read(out, step, name)
    ref_y = read(ref, step, name)
    delta = np.abs(got-ref_y)
    diff = np.abs(got-cpu)
    rel = np.linalg.norm(delta)/max(np.linalg.norm(ref_y), 1e-12)
    print(f"  {name:10} 同输入 CPU max_abs={diff.max():.7g} | 模型差异数={np.count_nonzero(delta)}/{got.size}"
          f" max_abs={delta.max():.7g} rel_l2={rel:.7g}")
    # 点积、归约存在累加顺序差异。逐元素部分针对本练习的固定输入严格检查。
    if name in ("swiglu", "block"):
        ok = not diff.any()
    else:
        ok = diff.max() <= 0.02 and np.linalg.norm(diff) <= 0.001*np.linalg.norm(cpu)
    if not ok:
        idx = tuple(map(int, np.unravel_index(diff.argmax(), got.shape)))
        sys.exit(f"检查 {name}，同输入最大误差位置 {idx} CPU={cpu[idx]} GPU={got[idx]}")
    return got


def test(step):
    launch(mode, step)
    h = read(src, step, "residual")
    print(f"step{step} T={len(h)}")
    norm = bf(h / np.sqrt(np.mean(h*h, axis=1, keepdims=True)+1e-6))
    u = verify(step, "norm2", bf(norm * weight("post_attention_layernorm")))
    if mode == "norm":
        return
    g = verify(step, "gate_proj", bf(u @ weight("mlp.gate_proj").T))
    v = verify(step, "up_proj", bf(u @ weight("mlp.up_proj").T))
    if mode == "up":
        return
    y = verify(step, "swiglu", bf(bf(g/(1+np.exp(-g)))*v))
    down = verify(step, "down_proj", bf(y @ weight("mlp.down_proj").T))
    verify(step, "block", bf(h+down))


if mode == "trace":
    trace()
else:
    if mode in ("toy", "full", "chain"):
        toy()
    if mode != "toy":
        print("残差输入", src)
        for step in (0, 1):
            test(step)
        print(f"{mode} PASS 同输入 CPU 检查通过，模型差异见上表")
