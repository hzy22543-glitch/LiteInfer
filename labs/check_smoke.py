"""实验一扩展输入。全量和拆分结果都对照本地 PyTorch 的末行 logits。"""
import json
from pathlib import Path
import subprocess
import sys

import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from check_model import measure, scores, top


@torch.inference_mode()
def main():
    model_file, out = map(Path, sys.argv[1:])
    model_dir = model_file.parent
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    sequence = encode("The capital of France is Paris. The capital of Japan is Tokyo. The capital of Germany is Berlin.")
    cases = {"single": [785], "repeat": [785, 6722, 6722, 6722, 374],
             "chinese": encode("中国的首都是")}
    for n in (15, 16, 17):
        if len(sequence) < n:
            raise ValueError("测试序列太短")
        cases[f"len{n}"] = sequence[:n]
    dest = out/"smoke"
    dest.mkdir()
    info = dict(cases=cases, torch=torch.__version__, transformers=transformers.__version__,
                model=str(model_dir), attention="eager", dtype="bfloat16", capacity=17)
    (dest/"manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    data = "".join(f"{len(ids)} " + " ".join(map(str, ids)) + "\n" for ids in cases.values())
    subprocess.run([out/"model", "smoke", model_file, dest], input=data, text=True, check=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).eval().to("cuda")
    failures = []
    for i, (name, ids) in enumerate(cases.items()):
        tag = f"case{i}"
        print(f"\n{tag} {name} T={len(ids)} {tokenizer.decode(ids)!r}")
        logits = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=True).logits
        logits[0, -1].float().cpu().numpy().astype("<f4").tofile(dest/f"{tag}_ref.f32")
        ref, full = scores(dest, tag+"_ref"), scores(dest, tag+"_full")
        print("ref ", top(ref))
        print("full", top(full))
        pairs = [("全量 vs 模型", ref, full)]
        if len(ids) > 1:
            inc = scores(dest, tag+"_inc")
            print("inc ", top(inc))
            pairs.extend([("增量 vs 模型", ref, inc), ("增量 vs 全量", full, inc)])
        for label, a, b in pairs:
            if not measure(label, a, b) or a.argmax() != b.argmax():
                failures.append((name, label))
    if failures:
        sys.exit(f"请检查 {failures}")
    print("smoke PASS 六组输入，五组增量对拍，容量边界检查通过")


if __name__ == "__main__":
    main()
