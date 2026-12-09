#!/usr/bin/env python3
"""VRAM / file-size budget for Qwen4-35B-A3B quantization scenarios.

Parameter counts are the exact per-category sums from all 33 BF16
safetensors headers (scripts/param_counts.py, run 2026-12-09; totals
in docs/param_counts.json if present, else the embedded copy below).

Units: GB = 1e9 bytes (HF file sizes), GiB = 2**30 bytes (VRAM:
12288 MiB = 12.0 GiB = 12.885 GB).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Exact counts (params) by category -- see docs/RESEARCH.md section 1.
COUNTS = {
    "moe_routed_experts": 32.212e9,
    "ple_ngram_engram": 20.480e9,
    "gated_deltanet_attn": 1.012e9,
    "mtp_head": 0.859e9,
    "lm_head": 0.509e9,
    "token_embedding": 0.509e9,
    "vision_tower": 0.447e9,
    "hyper_connection": 0.343e9,
    "sparse_full_attn": 0.286e9,
    "shared_experts_routers_norms_ple_small": 0.15e9,
}
# NOTE: category values above are rounded from the exact header sums
# (printed to 3 decimals of a billion). Totals may differ by <0.4%
# from the exact 56.823B; the exact table is in docs/RESEARCH.md.

VRAM_GIB = 12288 / 1024  # 12.0 GiB
GB_PER_GIB = 1.073741824

FORMATS = {
    # name: (bits per weight, description)
    "PTQ1_0": (1.75, "ternary, group128 FP16 scale, base-3 packing (Prism fork)"),
    "PQ2_0": (2.13, "ternary-ish 2-bit packing, group128 (Prism fork)"),
    "Q2_0_g64": (2.25, "upstream Q2_0 group64 (stock llama.cpp)"),
    "1bit_g128": (1.125, "illustrative 1-bit codes + FP16 scale/128"),
    "IQ2_K-ish": (2.06, "for comparison only"),
}


def kv_cache_gib(ctx: int, kv_bytes: int = 2) -> float:
    """10 full-attention layers x 2 KV heads x 256 dim x 2 (K+V) x kv_bytes."""
    per_token = 10 * 2 * 256 * 2 * kv_bytes
    return per_token * ctx / 2**30


def scenario(drop: set[str], fmt: str, precise_extra_gb: float = 0.4,
             ctx: int = 8192, overhead_gib: float = 0.75) -> dict:
    kept = {k: v for k, v in COUNTS.items() if k not in drop}
    n_kept = sum(kept.values())
    bpw, _ = FORMATS[fmt]
    weights_gb = n_kept * bpw / 8 / 1e9
    weights_gib = weights_gb / GB_PER_GIB
    total_gib = weights_gib + precise_extra_gb / GB_PER_GIB + kv_cache_gib(ctx) + overhead_gib
    return {
        "kept_params_B": n_kept / 1e9,
        "weights_GB": weights_gb,
        "weights_GiB": weights_gib,
        "precise_extra_GB": precise_extra_gb,
        "kv_GiB": kv_cache_gib(ctx),
        "overhead_GiB": overhead_gib,
        "total_GiB": total_gib,
        "fits_12GiB": total_gib <= VRAM_GIB,
        "headroom_GiB": VRAM_GIB - total_gib,
    }


SCENARIOS = [
    ("Full checkpoint, nothing dropped", set(), "PTQ1_0"),
    ("Drop engram only", {"ple_ngram_engram"}, "PTQ1_0"),
    ("Drop engram+vision (text-only)", {"ple_ngram_engram", "vision_tower"}, "PTQ1_0"),
    ("Drop engram+vision+MTP", {"ple_ngram_engram", "vision_tower", "mtp_head"}, "PTQ1_0"),
    ("Text-only, Q2_0_g64 (upstream)", {"ple_ngram_engram", "vision_tower"}, "Q2_0_g64"),
    ("Text-only, PQ2_0 (Prism fork)", {"ple_ngram_engram", "vision_tower"}, "PQ2_0"),
    ("Text-only, 1-bit/g128", {"ple_ngram_engram", "vision_tower"}, "1bit_g128"),
    ("Drop engram+vision+MTP, 1-bit/g128", {"ple_ngram_engram", "vision_tower", "mtp_head"}, "1bit_g128"),
    ("Nothing dropped, 1-bit/g128", set(), "1bit_g128"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--counts", default=str(Path(__file__).parent.parent / "docs" / "param_counts.json"),
                    help="optional exact-counts JSON from param_counts.py")
    args = ap.parse_args()
    p = Path(args.counts)
    if p.exists():
        counts = json.loads(p.read_text())
        global COUNTS
        COUNTS = {k: float(v) for k, v in counts.items()}
        print(f"(using exact counts from {args.counts})")
    print(f"VRAM budget: {VRAM_GIB:.1f} GiB   ctx={args.ctx}   "
          "(precise tensors +0.4 GB, runtime overhead +0.75 GiB assumed)\n")
    print(f"{'scenario':44s} {'params':>7s} {'fmt':9s} {'weights':>9s} {'total':>8s}  fits?")
    print("-" * 96)
    for name, drop, fmt in SCENARIOS:
        r = scenario(drop, fmt, ctx=args.ctx)
        print(f"{name:44s} {r['kept_params_B']:6.2f}B {fmt:9s} "
              f"{r['weights_GB']:7.2f}GB {r['total_GiB']:6.2f}GiB  "
              f"{'YES' if r['fits_12GiB'] else 'no '}  (headroom {r['headroom_GiB']:+.2f} GiB)")
    print("\nKV cache (fp16): " + ", ".join(
        f"ctx {c}: {kv_cache_gib(c):.2f} GiB" for c in (8192, 32768, 131072)))


if __name__ == "__main__":
    main()
