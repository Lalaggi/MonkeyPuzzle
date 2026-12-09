#!/usr/bin/env python3
"""Run the full streaming GPTQ quantization + endpoints.

Usage (from repo root):
  .venv/bin/python scripts/run_quantize.py \
      --checkpoint models/hf/Qwen4-35B-A3B \
      --calib data/calib_wikitext.npy \
      --out runs/monkeypuzzle-v1 \
      [--batch 8] [--stop-after N] [--no-resume]

Resumable: per-layer state files under <out>/layers/ are reused when
present (the quantized prefix is re-applied and activations recomputed).
Endpoints (lm_head, embed_tokens) are quantized after the last layer.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from squishml.streaming import StreamQuantizer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=str(ROOT / "models/hf/Qwen4-35B-A3B"))
    ap.add_argument("--calib", default=str(ROOT / "data/calib_wikitext.npy"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    calib = torch.from_numpy(np.load(args.calib).astype(np.int64))
    print(f"calib {tuple(calib.shape)} from {args.calib}")
    q = StreamQuantizer(args.checkpoint, device="cuda", dtype=torch.bfloat16)
    t0 = time.time()
    try:
        n_done, inps, calib_ids, ranges = q.quantize(
            calib, args.out, batch=args.batch, damp=args.damp,
            stop_after=args.stop_after, resume=not args.no_resume)
    except KeyboardInterrupt as e:
        print(f"stopped: {e} (layers so far saved; rerun to resume)")
        raise SystemExit(1)
    print(f"decoder layers done in {time.time() - t0:.0f}s ({n_done} tensors)")
    if args.stop_after is None:
        q.quantize_endpoints(inps, calib_ids, ranges, args.out, damp=args.damp)
        print(f"endpoints done; total {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
