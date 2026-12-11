#!/usr/bin/env python3
"""Blockwise scale distillation pilot/full run.

Usage:
  .venv/bin/python scripts/run_blockwise.py \
      --calib data/calib_v2.npy --in-dir runs/monkeypuzzle-v2 \
      --out runs/monkeypuzzle-v3 --layers 0-7 --steps 30 --lr 0.002
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from squishml.blockwise import BlockwiseTrainer


def parse_layers(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=str(ROOT / "models/hf/Qwen4-35B-A3B"))
    ap.add_argument("--calib", default=str(ROOT / "data/calib_v2.npy"))
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", required=True, help="e.g. 0-7 or 0,1,2,39")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--keep-precise-hf", default="",
                    help="comma-separated HF rel-name substrings to keep BF16 frozen in student")
    args = ap.parse_args()

    calib = torch.from_numpy(np.load(args.calib).astype(np.int64))
    print(f"calib {tuple(calib.shape)}")
    keep = [s for s in args.keep_precise_hf.split(",") if s]
    trainer = BlockwiseTrainer(args.checkpoint, device="cuda", dtype=torch.bfloat16,
                               keep_hf_patterns=keep)
    reports = trainer.run(calib, Path(args.in_dir), Path(args.out),
                          parse_layers(args.layers), steps=args.steps,
                          lr=args.lr, batch=args.batch)
    for li, r in sorted(reports.items()):
        print(f"layer {li}: loss {r['loss_first5']:.5f} -> {r['loss_last5']:.5f}")


if __name__ == "__main__":
    main()
