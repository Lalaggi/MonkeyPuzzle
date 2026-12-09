#!/usr/bin/env python3
"""Pack WikiText-2 train into calibration blocks [N, 2048] int32.

Uses the Qwen4 tokenizer-compat tokenizer.json via the `tokenizers`
library. Blocks are evenly spaced over the tokenized train stream
(deterministic, no RNG). Output: .npy for the streaming quantizer.

Usage: .venv/bin/python scripts/prepare_calib.py [--blocks 128]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--text", default=str(ROOT / "data/wikitext-2-raw/wiki.train.raw"))
    ap.add_argument("--tokenizer",
                    default=str(ROOT / "models/hf/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json"))
    ap.add_argument("--out", default=str(ROOT / "data/calib_wikitext.npy"))
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    text = Path(args.text).read_text(encoding="utf-8", errors="ignore")
    print(f"text chars: {len(text)}")
    # encode in chunks to bound memory; tokenizers handles long strings fine
    ids = tok.encode(text).ids
    print(f"tokens: {len(ids)}")
    arr = np.asarray(ids, dtype=np.int32)
    n_blocks = len(arr) // args.seq_len
    blocks = arr[: n_blocks * args.seq_len].reshape(n_blocks, args.seq_len)
    if n_blocks > args.blocks:
        pick = np.linspace(0, n_blocks - 1, args.blocks).astype(int)
        blocks = blocks[pick]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, blocks)
    print(f"wrote {out}: {blocks.shape} int32")


if __name__ == "__main__":
    main()
