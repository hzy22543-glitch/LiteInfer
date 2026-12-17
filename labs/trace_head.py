"""用准备实验的 BF16 文件重算 Qwen2.5-1.5B 第 0 层的一个注意力头。"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare import read_tensor


def rotate(rows, positions, theta):
    # 每行的第 i 维和第 i+64 维组成一个平面。
    half = rows.shape[-1] // 2
    angle = positions[:, None] * theta ** (-np.arange(half) / half)
    a, b = np.split(rows, 2, axis=-1)
    c, s = np.cos(angle), np.sin(angle)
    return np.concatenate((a * c - b * s, b * c + a * s), axis=-1)


def eager_replay(q, k, v, pos):
    # 用 CPU 模拟参考路径的舍入点，硬件与归约次序仍可能影响结果。
    import torch

    def rope(rows, positions):
        x = torch.tensor(rows, dtype=torch.bfloat16)
        freq = 1.0 / (1e6 ** (torch.arange(64).float() / 64))
        angle = positions[:, None].float() * freq
        angle = torch.cat([angle, angle], dim=-1)
        a, b = x.chunk(2, dim=-1)
        return x * angle.cos().bfloat16() + torch.cat([-b, a], -1) * angle.sin().bfloat16()

    query = rope(q, torch.tensor([pos]))
    keys = rope(k, torch.arange(pos + 1))
    scores = (query @ keys.T) * (128 ** -0.5)
    weights = scores.float().softmax(dim=-1).bfloat16()
    out = weights @ torch.tensor(v, dtype=torch.bfloat16)
    return [x[0].float().numpy() for x in (scores, weights, out)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref", type=Path)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--head", type=int, default=0)
    parser.add_argument("--row", type=int, help="本步内的行号，默认最后一行")
    args = parser.parse_args()
    manifest = json.loads((args.ref / "manifest.json").read_text())
    if not manifest.get("layer0"):
        parser.error("请在导出时加 --trace-layer0")
    steps = manifest["steps"]
    if not 0 <= args.step < len(steps) or not 0 <= args.head < 12:
        parser.error("step 超出轨迹或 head 不在 0 到 11 之间")
    prompt = manifest["input_ids"]
    t = len(prompt) if args.step == 0 else 1
    row = t - 1 if args.row is None else args.row
    if not 0 <= row < t:
        parser.error(f"本步只有 {t} 行")
    ids = prompt + [entry["token"] for entry in steps[:args.step]]
    pos = len(ids) - t + row

    def load(step, name, heads):
        file = f"step{step}_{name}.bf16"
        count = len(prompt) if step == 0 else 1
        if manifest["layer0"][file] != [1, count, heads * 128]:
            parser.error(f"{file} 形状与 Qwen2.5-1.5B 不符")
        return read_tensor(args.ref / file).reshape(count, heads, 128)

    # trace 只有本轮新投影。按输入顺序拼出历史，再截到本行可见的位置。
    kv_head = args.head // 6

    def history(name):
        chunks = [load(i, name, 2)[:, kv_head] for i in range(args.step + 1)]
        return np.concatenate(chunks)[:pos + 1]

    q = load(args.step, "q_proj", 12)[row:row + 1, args.head]
    k, v = history("k_proj"), history("v_proj")
    bf_scores, bf_weights, bf_out = eager_replay(q, k, v, pos)
    # 从投影开始用双精度重算，刻意保留与 eager 中间舍入的差异。
    q = rotate(q, np.array([pos]), 1e6)[0]
    k = rotate(k, np.arange(pos + 1), 1e6)
    scores = k @ q / np.sqrt(128)
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    out = weights @ v
    ref = load(args.step, "attention", 12)[row, args.head]
    print(f"step={args.step} row={row} position={pos} Q={args.head} KV={kv_head}")
    print("position   token      score     weight       V[0]   weight*V[0]")
    for i, (score, w, value) in enumerate(zip(scores, weights, v[:, 0])):
        print(f"{i:8} {ids[i]:7} {score:10.5f} {w:10.6f} {value:10.6f} {w*value:13.7f}")
    print(f"sum={weights.sum():.6f} out[0]={out[0]:.8f} ref[0]={ref[0]:.8f}")
    print(f"FP64 max_abs (128 dims)={np.abs(out - ref).max():.8g}")
    print("BF16 scores", bf_scores)
    print("BF16 weights", bf_weights)
    print(f"BF16 out[0]={bf_out[0]:.8f} max_abs={np.abs(bf_out - ref).max():.8g}")


if __name__ == "__main__":
    main()
