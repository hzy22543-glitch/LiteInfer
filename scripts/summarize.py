"""Export compact tables from a full run. Raw weights and tensor dumps stay local."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
from compare import read_tensor


def write(folder, name, rows):
    with (folder / name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(reference, actual):
    if reference.shape != actual.shape:
        raise ValueError(f"shape mismatch {reference.shape}, {actual.shape}")
    delta = actual - reference
    return dict(n=actual.size, different=np.count_nonzero(delta),
                max_abs=f"{np.max(abs(delta)):.9g}",
                rel_l2=f"{np.linalg.norm(delta)/max(np.linalg.norm(reference), 1e-12):.9g}")


def ranking(x, prefix):
    a, b = np.argsort(-x, kind="stable")[:2]
    return {prefix + k: v for k, v in dict(
        top1=a, score1=x[a], top2=b, score2=x[b], margin=x[a]-x[b],
        tied_top1="|".join(map(str, np.flatnonzero(x == x[a])))).items()}


def logits(case, pair, ref_path, actual_path):
    ref, actual = [read_tensor(p).reshape(151936) for p in (ref_path, actual_path)]
    return dict(case=case, pair=pair, **metrics(ref, actual),
                **ranking(ref, "ref_"), **ranking(actual, "actual_"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run, dest = args.run.resolve(), args.output
    ref, layer, model, smoke = run/"ref", run/"layer", run/"model", run/"smoke/smoke"
    manifest = json.loads((ref/"manifest.json").read_text())
    inputs = json.loads((smoke/"manifest.json").read_text())
    checkpoints = []
    for variant in ("base", "bias", "aligned"):
        for filename, shape in manifest["layer0"].items():
            step, tag = Path(filename).stem.split("_", 1)
            x = read_tensor(ref/filename).reshape(shape)
            y = read_tensor(layer/variant/filename).reshape(shape)
            checkpoints.append(dict(variant=variant, step=step, tensor=tag, **metrics(x, y)))
    if len(checkpoints) != 3*4*14:
        raise ValueError("expected 14 checkpoints for each step and variant")
    default = [logits(f"step{i}", mode+"_vs_torch", ref/f"logits_{i}.f32",
                      model/mode/f"logits_{i}.f32") for mode in ("replay", "greedy") for i in range(4)]
    default.append(logits("Paris", "incremental_vs_full", model/"replay/six.f32",
                          model/"replay/logits_1.f32"))
    extended = []
    for i, (name, ids) in enumerate(inputs["cases"].items()):
        case = f"{name}_T{len(ids)}"
        full, inc, torch = [smoke/f"case{i}_{k}.f32" for k in ("full", "inc", "ref")]
        extended.append(logits(case, "full_vs_torch", torch, full))
        if len(ids) > 1:
            extended.append(logits(case, "incremental_vs_torch", torch, inc))
            extended.append(logits(case, "incremental_vs_full", full, inc))
    dest.mkdir(parents=True, exist_ok=False)
    for name, rows in [("layer.csv", checkpoints), ("generation.csv", default),
                       ("smoke.csv", extended)]:
        write(dest, name, rows)
    for meta in (manifest, inputs):
        meta.pop("model", None)
    (dest/"inputs.json").write_text(json.dumps(dict(default=manifest, extended=inputs),
                                              indent=2, ensure_ascii=False)+"\n")
    print(f"{len(checkpoints)} layer rows, {len(default)} generation rows, {len(extended)} smoke rows")


if __name__ == "__main__":
    main()
