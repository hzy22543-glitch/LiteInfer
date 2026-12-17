"""用同一份 BF16 输入独立重放第 0 层。trace 只跑 CPU，不要求先填写 CUDA。"""
from pathlib import Path
import subprocess
import sys
import numpy as np
from compare import read_tensor

mode = sys.argv[1]
ref, kv, out = map(Path, sys.argv[2:])
eager = mode == "eager"


def bits(x):
    u = np.asarray(x, dtype="<f4").view("<u4")
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype("<u2")


def bf(x):
    return (bits(x).astype("<u4") << 16).view("<f4").astype(float)


def data(step):
    q, k, v = [read_tensor(kv / f"step{step}_{p}.bf16")
               for p in ("q_rope", "k_cache", "v_cache")]
    return q.reshape(1 if step else 5, 12, 128), k.reshape(2, 8, 128), v.reshape(2, 8, 128)


def oracle(q, k, v, start, low=False):
    # 独立按 KV 头分组，使用矩阵乘法和三角掩码复核 CUDA。
    cast = bf if low else lambda x: x
    scores = np.full((len(q), 12, 8), -np.inf)
    y = np.empty_like(q)
    for h in range(2):
        g = slice(6*h, 6*h+6)
        s = cast(cast(q[:, g] @ k[h].T) / np.sqrt(128.0))
        mask = np.arange(8)[None, :] <= (start + np.arange(len(q)))[:, None]
        scores[:, g] = np.where(mask[:, None, :], s, -np.inf)
    w = np.exp(scores - scores.max(axis=-1, keepdims=True))
    w = cast(w / w.sum(axis=-1, keepdims=True))
    for h in range(2):
        g = slice(6*h, 6*h+6)
        y[:, g] = w[:, g] @ v[h]
    return scores, w, bf(y)


def trace():
    for step, r, n in [(1, 0, 6), (0, 2, 3)]:
        q, k, v = data(step)
        s, w, y = oracle(q, k, v, 5*step)
        se, we, ye = oracle(q, k, v, 5*step, True)
        print(f"step={step} row={r} pos={n-1} Q头=0 KV头=0，同一缓存，CPU 双精度重算")
        print("j  token     score       weight       V[j,0]    weight*V[j,0]   BF16分数   BF16权重")
        for j, token in enumerate("The capital of France is Paris".split()[:n]):
            a, b = w[r, 0, j], v[0, j, 0]
            print(f"{j}  {token:7s} {s[r,0,j]:10.4f} {a:12.7f} {b:12.7f} {a*b:14.8f}"
                  f" {se[r,0,j]:10.1f} {we[r,0,j]:12.7f}")
        print(f"输出第 0 维（写回 BF16）= {y[r,0,0]:.9g}，模拟 eager = {ye[r,0,0]:.9g}")


def run(name, inputs, start=0):
    q, k, v = inputs
    files = []
    for key, x in zip(("q", "k", "v"), inputs):
        path = out / f"{name}_input_{key}.bf16"
        bits(x).tofile(path)
        files.append(path)
    output = out / f"{name}_attention.bf16"
    debug = out / f"{name}_scores.f32"
    subprocess.run([out / "attention", *files, output, debug, str(len(q)), str(start), mode], check=True)
    expected, _, target = oracle(q, k, v, start, eager)
    actual = np.fromfile(debug, dtype="<f4").reshape(expected.shape)
    visible = np.isfinite(expected)
    # 忽略浮点累加顺序的微小误差，不允许漏算可见分数或写入未来分数。
    ok = np.where(visible, np.isclose(actual, expected, rtol=2e-6, atol=3e-4), np.isnan(actual))
    if not ok.all():
        i = tuple(map(int, np.argwhere(~ok)[0]))
        sys.exit(f"{name} 检查索引或投影 (row,qh,j)={i} expected={expected[i]} got={actual[i]}")
    print(f"{name} scores PASS 可见分数={visible.sum()}")
    if mode == "scores":
        return
    y = read_tensor(output).reshape(q.shape)
    delta = np.abs(y-target)
    if name in ("gqa", "causal"):
        ok = delta == 0
    else:
        ok = delta <= 1e-4 + np.abs(target) * 0.008
    if not ok.all():
        i = tuple(map(int, np.argwhere(~ok)[0]))
        sys.exit(f"{name} 检查 KV 头映射、softmax 与 V 加权 (row,qh,d)={i} expected={target[i]} got={y[i]}")
    print(f"{name} output PASS 同输入 CPU 对照 max_abs={delta.max():.8g}")
    if name in ("step0", "step1"):
        baseline = read_tensor(ref / output.name).reshape(q.shape)
        diff = np.abs(y-baseline)
        index = tuple(map(int, np.unravel_index(diff.argmax(), diff.shape)))
        print(f"  与模型文件比较 max_abs={diff.max():.8g} rel_l2={np.linalg.norm(diff)/np.linalg.norm(baseline):.8g}"
              f" worst(row,qh,d)={index} ref={baseline[index]:.8g} got={y[index]:.8g}")
    return y


def toys():
    q = np.zeros((3, 12, 128))
    k = np.zeros((2, 8, 128))
    v = np.full_like(k, -200)
    v[0, :3], v[1, :3] = 1, 9
    y = run("gqa", (q, k, v))
    print("  每个 Q 头的第 0 维", y[0, :, 0])
    v[:, :3] = np.array([2, 4, 12])[:, None]
    y = run("causal", (q, k, v))
    print("  三行输出", y[:, 0, 0])
    # 高分且不相等，检查减最大值、点积缩放与 start_pos 非零。
    q[0, :, 0] = 128
    k[:, :3, 0] = [16, 16.125, 16]
    run("stable", (q[:1], k, v), 2)
    # 同一序列分别跑 5 行、6 行及单行增量。固定种子，输入先转 BF16。
    rng = np.random.default_rng(42)
    q, k, v = [bf(rng.normal(size=shape)) for shape in ((6, 12, 128), (2, 8, 128), (2, 8, 128))]
    a = run("five", (q[:5], k, v))
    b = run("six", (q, k, v))
    c = run("decode", (q[5:], k, v), 5)
    np.testing.assert_array_equal(a, b[:5])
    np.testing.assert_array_equal(c, b[5:])
    print("前缀不变性、增量与全量第 6 行一致 PASS")


if mode == "trace":
    trace()
else:
    if mode != "scores":
        toys()
    if mode != "toy":
        for step in (0, 1):
            run(f"step{step}", data(step), 5*step)
