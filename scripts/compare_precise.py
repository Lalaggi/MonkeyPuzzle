#!/usr/bin/env python3
"""Compare our precise GGUF against the Unsloth reference GGUF, tensor by
tensor (dequantized). Validates converter transforms (row/col perms,
norm +1, splits) empirically: a wrong perm shows up as ~100% relative
error instead of the reference quant's own small error.

Usage: python3 scripts/compare_precise.py OURS.gguf REF.gguf [--pattern SUBSTR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))

import gguf  # noqa: E402
from gguf import GGUFReader  # noqa: E402


def load_float(tensor_map: dict, name: str) -> np.ndarray | None:
    t = tensor_map[name]
    try:
        arr = gguf.dequantize(t.data, t.tensor_type)
    except Exception:
        return None
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    return arr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ours")
    ap.add_argument("ref")
    ap.add_argument("--pattern", default=None)
    ap.add_argument("--show", type=int, default=40)
    args = ap.parse_args()

    ro = GGUFReader(args.ours)
    rr = GGUFReader(args.ref)
    ours = {t.name: t for t in ro.tensors}
    refs = {t.name: t for t in rr.tensors}
    # (load_float takes the name->tensor map; adjust call sites below)
    common = sorted(set(ours) & set(refs))
    if args.pattern:
        common = [n for n in common if args.pattern in n]
    results = []
    skipped = 0
    for name in common:
        a = load_float(ours, name)
        b = load_float(refs, name)
        if a is None or b is None or a.shape != b.shape:
            skipped += 1
            continue
        denom = np.linalg.norm(b) + 1e-12
        rel = float(np.linalg.norm(a - b) / denom)
        results.append((rel, name, ours[name].tensor_type.name, refs[name].tensor_type.name))
    results.sort(reverse=True)
    print(f"compared {len(results)} tensors ({skipped} skipped), worst {args.show}:")
    for rel, name, ta, tb in results[: args.show]:
        print(f"  {rel:9.4f}  {name:55s} ours={ta} ref={tb}")
    if results:
        rels = np.array([r[0] for r in results])
        print(f"median rel err {np.median(rels):.4f}, "
              f"tensors >0.35: {int((rels > 0.35).sum())}")


if __name__ == "__main__":
    main()
