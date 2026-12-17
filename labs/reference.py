"""Export raw token IDs and FP32 logits for a native Qwen decoder to compare."""
import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def trace_layer0(model, output, manifest):
    """记录每步第 0 层的输入输出。线性层的输入也能用来单独重放 GEMV。"""
    layer = model.model.layers[0]
    manifest["layer0"] = {}

    def save(name, tensor):
        # 以原始 BF16 位模式写盘，C++ 可以直接读入连续缓冲区。
        step = len(manifest["steps"])
        file = f"step{step}_{name}.bf16"
        if tensor.dtype != torch.bfloat16 or not torch.isfinite(tensor).all():
            raise ValueError(f"unexpected tensor at {file}: {tensor.dtype}")
        data = tensor.detach().contiguous().cpu()
        data.view(torch.int16).numpy().astype("<i2", copy=False).tofile(output / file)
        manifest["layer0"][file] = list(data.shape)

    def hook(module, inputs, result):
        name = names[module]
        if name == "norm1":
            save("embedding", inputs[0])
        elif name == "norm2":
            save("residual", inputs[0])
        elif name == "o_proj":
            save("attention", inputs[0])
        elif name == "down_proj":
            save("swiglu", inputs[0])
        save(name, result)

    names = {
        layer.input_layernorm: "norm1", layer.post_attention_layernorm: "norm2",
        layer.self_attn.q_proj: "q_proj", layer.self_attn.k_proj: "k_proj",
        layer.self_attn.v_proj: "v_proj", layer.self_attn.o_proj: "o_proj",
        layer.mlp.gate_proj: "gate_proj", layer.mlp.up_proj: "up_proj",
        layer.mlp.down_proj: "down_proj", layer: "block",
    }
    for module in names:
        module.register_forward_hook(hook)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--trace-layer0", action="store_true",
                        help="export BF16 Qwen2 layer 0 checkpoints for each step")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.trace_layer0 and args.dtype != "bfloat16":
        parser.error("--trace-layer0 requires bfloat16")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=getattr(torch, args.dtype),
        attn_implementation="eager",
    ).eval().to("cuda")
    ids = tokenizer(args.prompt, return_tensors="pt", add_special_tokens=False).input_ids
    if ids.numel() == 0:
        parser.error("prompt must give at least one token")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(prompt=args.prompt, input_ids=ids[0].tolist(), steps=[],
                    model=str(args.model.resolve()), torch=torch.__version__,
                    transformers=transformers.__version__, dtype=args.dtype, attention="eager")
    current = ids.to("cuda")
    if args.trace_layer0:
        trace_layer0(model, args.output, manifest)
    cache = None
    for step in range(args.steps):
        result = model(input_ids=current, past_key_values=cache, use_cache=True)
        cache = result.past_key_values
        logits = result.logits[0, -1].float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError(f"non-finite logits at step {step}")
        file = f"logits_{step}.f32"
        logits.numpy().astype("<f4", copy=False).tofile(args.output / file)
        token = logits.argmax().item()
        manifest["steps"].append(dict(file=file, size=logits.numel(), token=token))
        current = torch.tensor([[token]], device="cuda")
    report = json.dumps(manifest, indent=2, ensure_ascii=False)
    (args.output / "manifest.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
