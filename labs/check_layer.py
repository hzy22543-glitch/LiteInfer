"""只在 GPU 完成后读参考文件，比较第 0 层的 14 个检查点。"""
from pathlib import Path
import subprocess
import sys
import numpy as np
from compare import read_tensor

mode = sys.argv[1]
model, ref, out = map(Path, sys.argv[2:])
names = ("embedding norm1 q_proj k_proj v_proj attention o_proj residual "
         "norm2 gate_proj up_proj swiglu down_proj block").split()
names = names[:{"qkv":5, "attn":8}.get(mode, 14)]
widths = dict(k_proj=256, v_proj=256, k_rope=256, gate_proj=8960, up_proj=8960, swiglu=8960)


def tensor(folder, tag, name):
    rows = {"step0":5, "six":6}.get(tag, 1)
    return read_tensor(folder/f"{tag}_{name}.bf16").reshape(rows, widths.get(name, 1536))


def stats(a, b):
    delta = np.abs(a-b)
    return np.count_nonzero(delta), delta.max(), np.linalg.norm(delta)/max(np.linalg.norm(b), 1e-12)


def inspect_cache(dest, tag, history):
    # 独立从各步实际 kr、v 拼出应有历史，直接比 BF16 位模式。
    for kind, source in (("k","k_rope"), ("v","v_proj")):
        rows = np.concatenate([tensor(dest, t, source) for t in history])
        expect = rows.reshape(-1, 2, 128).transpose(1, 0, 2)
        raw = np.fromfile(dest/f"{tag}_{kind}_cache.bf16", "<u2").reshape(2, 8, 128)
        bits = (expect.astype("<f4").view("<u4") >> 16).astype("<u2")
        if not np.array_equal(raw[:, :len(rows)], bits) or not (raw[:, len(rows):] == 65535).all():
            sys.exit(f"{tag} {kind} 缓存内容或未使用区不符，检查写入结果")


def report(dest, tag, history, precision):
    if mode != "qkv":
        inspect_cache(dest, tag, history)
    first = None
    failures = []
    print(tag, "检查点       差异项/总数        max_abs      rel_l2")
    for name in names:
        a,b = tensor(dest,tag,name),tensor(ref,tag,name)
        count,err,rel = stats(a,b)
        if count and first is None:
            first = name
        if mode!="compare" or name in ("q_proj","k_proj","v_proj","attention","block"):
            print(f"  {name:11} {count:5}/{a.size:<5} {err:13.6g} {rel:12.6g}")
        # 此处只给本机默认输入、aligned 路径设置教学回归线。双对照路径只报告模型误差。
        if precision=="aligned" and ((name in ("embedding","norm1") and count) or rel>0.002 or err>0.02):
            failures.append(name)
        if name in ("residual","block"):
            left,right = ("embedding","o_proj") if name=="residual" else ("residual","down_proj")
            x = tensor(dest,tag,left)+tensor(dest,tag,right)
            u = x.astype("<f4").view("<u4")
            y = ((u+32767+((u>>16)&1))&0xffff0000).view("<f4")
            if not np.array_equal(a,y):
                sys.exit(f"{tag} {name} 残差不匹配")
    print("  首个差异",first or "无")
    if failures:
        sys.exit(f"{tag} 首个超出本组回归线的检查点 {failures[0]}")


def six_vs_split(dest, precision):
    inspect_cache(dest,"six",["six"])
    print("全量 6 行 vs 5+1，分别报告前五行和 Paris 的相对 L2 误差")
    for name in names:
        whole = tensor(dest,"six",name)
        first = tensor(dest,"step0",name)
        last = tensor(dest,"step1",name)
        _,_,pre = stats(first,whole[:5])
        _,_,end = stats(last,whole[5:])
        if name in ("q_proj","k_proj","v_proj","attention","block"):
            print(f"  {name:11} prefix={pre:.7g} Paris={end:.7g}")
        if precision=="aligned" and max(pre,end)>0.01:
            sys.exit(f"检查全量与增量 {name} 差异")


if mode=="trace":
    print("固定输入 ID，GPU 前向只读模型与 token。下表显示对照文件的形状和 Paris 首元素。")
    for name in names:
        x,y=tensor(ref,"step0",name),tensor(ref,"step1",name)
        print(f"{name:12} {str(x.shape):12} {str(y.shape):12} {y[0,0]:.9g}")
    sys.exit(0)

for precision in (["base","bias","aligned"] if mode=="compare" else ["aligned"]):
    dest=out/precision
    dest.mkdir()
    print("精度路径",precision)
    action="replay" if mode=="compare" else mode
    rc=subprocess.run([out/"layer",action,model,dest,precision]).returncode
    if rc:
        sys.exit(rc)
    history=[]
    for i in range(4 if action=="replay" else 1):
        history.append(f"step{i}")
        report(dest,history[-1],history,precision)
    if action=="replay":
        six_vs_split(dest,precision)
print(mode, "PASS 第 0 层 aligned 检查通过")
