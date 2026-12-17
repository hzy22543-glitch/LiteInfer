"""实验一默认 prompt 的四步检查。只在 Python 中读取参考文件。"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from compare import read_tensor


def scores(folder, tag):
    return read_tensor(folder / f"{tag}.f32").reshape(151936)


def top(x):
    a, b = np.argsort(-x, kind="stable")[:2]
    tied = np.flatnonzero(x == x[b]).tolist()
    extra = f" 与第二项同分的ID={tied}" if len(tied) > 1 else ""
    return f"top1={a}({x[a]:g}) top2={b}({x[b]:g}) margin={x[a]-x[b]:g}{extra}"


def measure(label, ref, actual, max_limit=0.5, l2_limit=0.04):
    if actual.shape != ref.shape:
        raise ValueError(f"{label} 形状不符 {actual.shape} vs {ref.shape}")
    delta = np.abs(actual-ref)
    err = delta.max()
    rel = np.linalg.norm(delta)/max(np.linalg.norm(ref), 1e-12)
    print(f"{label} max_abs={err:.8g} rel_l2={rel:.8g}")
    return err <= max_limit and rel <= l2_limit


def check(mode, model, ref, out, references):
    dest = out/mode
    dest.mkdir()
    print(f"\n运行 {mode}")
    proc = subprocess.run([out/"model", mode, model, dest])
    if proc.returncode:
        sys.exit(proc.returncode)
    if mode == "one":
        a = read_tensor(dest/"after_swap.bf16").reshape(5, 1536)
        r = read_tensor(ref/"step0_block.bf16").reshape(5, 1536)
        if not measure("第 0 层交换后的 t.x vs 模型 block", r, a, 0.02, 0.002):
            sys.exit("检查输入、层号和交换时机")
        print("one PASS 单层传递通过")
        return

    failures = []
    ids = []
    for s in range(1 if mode == "prefill" else 4):
        r = references[s]
        x = scores(dest, f"logits_{s}")
        ids.append(int(x.argmax()))
        print(f"step{s} ref    {top(r)}\n      actual {top(x)}")
        ok = measure(f"step{s} vs 模型", r, x)
        if not ok or x.argmax() != r.argmax():
            failures.append(f"step{s}")
            if mode == "greedy" and x.argmax() != r.argmax():
                print("生成已分叉，后续输入可能不同。用 replay 固定输入再定位。")
                break
    if mode == "replay":
        six = scores(dest, "six")
        inc = scores(dest, "logits_1")
        print("全量六行末行", top(six))
        if not measure("5+1 vs 全量 6", six, inc) or six.argmax() != inc.argmax():
            failures.append("5+1 vs 全量 6")
    if failures:
        sys.exit("未通过 " + "、".join(failures))
    print(f"{mode} PASS 预测 ID {ids}")


def main():
    mode = sys.argv[1]
    model, ref, out = map(Path, sys.argv[2:])
    manifest = json.loads((ref/"manifest.json").read_text())
    references = [scores(ref, f"logits_{s}") for s in range(4)]
    if (manifest["input_ids"] != [785, 6722, 315, 9625, 374]
            or [int(x.argmax()) for x in references] != [12095, 13, 576, 6722]):
        sys.exit("当前练习使用默认 prompt 和四步参考，请检查 RUN/ref")
    if mode == "trace":
        print("只读参考", manifest["prompt"], manifest["input_ids"])
        for s, x in enumerate(references):
            start, rows = (0, 5) if s == 0 else (4+s, 1)
            print(f"step{s} start_pos={start} T={rows} cached_len={start+rows} {top(x)}")
        return
    modes = ("one", "prefill", "replay", "greedy") if mode == "all" else (mode,)
    for task in modes:
        check(task, model, ref, out, references)


if __name__ == "__main__":
    main()
