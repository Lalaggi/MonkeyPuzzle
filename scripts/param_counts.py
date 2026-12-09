#!/usr/bin/env python3
"""Exact per-category parameter counts for Qwen/Qwen4-35B-A3B.

Fetches only the safetensors *headers* of all 33 shards from
huggingface.co (HTTP Range requests, ~2 KB per shard -- no weight
downloads), sums numel per tensor category, prints a table and
optionally writes JSON for scripts/budget.py.

Usage: python3 scripts/param_counts.py [--out docs/param_counts.json]
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import urllib.request
from collections import Counter

BASE = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
NSHARD = 33


def category(k: str) -> str:
    if "ngram_embedding" in k:
        return "ple_ngram_engram"
    if ".ple." in k:
        return "ple_small"
    if k.startswith("model.visual"):
        return "vision_tower"
    if k.startswith("mtp."):
        return "mtp_head"
    if "embed_tokens" in k:
        return "token_embedding"
    if k.startswith("lm_head"):
        return "lm_head"
    if ".mlp.experts." in k:
        return "moe_routed_experts"
    if "shared_expert" in k and "shared_expert_gate" not in k:
        return "shared_experts"
    if ".mlp.gate.weight" in k or "shared_expert_gate" in k:
        return "router_gates"
    if "linear_attn" in k:
        return "gated_deltanet_attn"
    if "self_attn" in k:
        return "sparse_full_attn"
    if "hyper_connection" in k:
        return "hyper_connection"
    return "norms_other_small"


def fetch_header(fname: str) -> dict:
    req = urllib.request.Request(BASE + fname, headers={"Range": "bytes=0-7"})
    with urllib.request.urlopen(req) as r:
        n = struct.unpack("<Q", r.read(8))[0]
    req = urllib.request.Request(BASE + fname, headers={"Range": f"bytes=0-{8 + n - 1}"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read()[8:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="write counts JSON here")
    args = ap.parse_args()
    tot: Counter[str] = Counter()
    cnt: Counter[str] = Counter()
    for i in range(1, NSHARD + 1):
        fname = f"model-{i:05d}-of-{NSHARD:05d}.safetensors"
        for k, v in fetch_header(fname).items():
            if k == "__metadata__":
                continue
            c = category(k)
            tot[c] += math.prod(v["shape"]) if v["shape"] else 1
            cnt[c] += 1
        print(f"{fname}: ok", flush=True)
    grand = sum(tot.values())
    print(f"\n{'category':42s} {'params':>16s} {'B':>8s}  tensors")
    for c in sorted(tot, key=lambda c: -tot[c]):
        print(f"{c:42s} {tot[c]:16,d} {tot[c] / 1e9:8.3f}  {cnt[c]}")
    print(f"{'TOTAL':42s} {grand:16,d} {grand / 1e9:8.3f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(tot), f, indent=2, sort_keys=True)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
