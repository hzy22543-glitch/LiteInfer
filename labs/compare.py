"""Compare two flat little-endian BF16 or FP32 dumps in the same logical order."""
import argparse
from pathlib import Path

import numpy as np


def read_tensor(path):
    if path.suffix not in (".bf16", ".f32"):
        raise ValueError(f"{path}: expected a .bf16 or .f32 file")
    dtype = np.dtype("<u2" if path.suffix == ".bf16" else "<f4")
    size = path.stat().st_size
    if not size or size % dtype.itemsize:
        raise ValueError(f"{path}: invalid byte count {size}")
    data = np.fromfile(path, dtype=dtype)
    if path.suffix == ".bf16":
        # BF16 保存了 FP32 的高 16 位，低位补零后按浮点解释。
        data = (data.astype("<u4") << 16).view("<f4")
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: NaN or Inf")
    return data.astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--exact", action="store_true", help="fail on any numerical difference")
    args = parser.parse_args()
    ref, actual = read_tensor(args.reference), read_tensor(args.actual)
    if ref.size != actual.size:
        parser.error(f"element counts differ: {ref.size} vs {actual.size}")
    delta = np.abs(actual - ref)
    index = delta.argmax()
    relative = np.linalg.norm(delta) / max(np.linalg.norm(ref), 1e-12)
    print(f"n={ref.size} max_abs={delta[index]:.8g} rel_l2={relative:.8g}")
    print(f"worst_index={index} ref={ref[index]:.8g} actual={actual[index]:.8g}")
    if args.exact and delta[index] != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
