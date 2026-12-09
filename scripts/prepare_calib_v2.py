#!/usr/bin/env python3
"""Build calibration v2: WikiText blocks + AYOT trace blocks -> [256, 2048].

Trace conversations are rendered with the GGUF chat template (extracted
from the reference file) as:
  system "You are a helpful assistant" / user prompt / assistant answer
(with <think>...</think> prepended when the teacher returned reasoning).
Rendered texts are tokenized and stream-packed into 2048-token blocks,
concatenated after EOS between documents. WikiText blocks are taken from
data/calib_wikitext.npy (evenly spaced over train).

Usage: .venv/bin/python scripts/prepare_calib_v2.py [--trace-blocks 160]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wiki-blocks", type=int, default=96)
    ap.add_argument("--trace-blocks", type=int, default=160)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--traces", default=str(ROOT / "data/traces.jsonl"))
    ap.add_argument("--wiki", default=str(ROOT / "data/calib_wikitext.npy"))
    ap.add_argument("--reference",
                    default=str(ROOT / "models/unsloth-qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"))
    ap.add_argument("--out", default=str(ROOT / "data/calib_v2.npy"))
    args = ap.parse_args()

    import jinja2
    from gguf import GGUFReader
    from tokenizers import Tokenizer

    with GGUFReader(args.reference) as r:
        template = r.fields["tokenizer.chat_template"].contents()
    env = jinja2.Environment()
    tmpl = env.from_string(template)

    def render(rec: dict) -> str:
        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": rec["prompt"]},
        ]
        assistant = {"role": "assistant", "content": rec["completion"]}
        if rec.get("reasoning"):
            assistant["reasoning_content"] = rec["reasoning"]
        messages.append(assistant)
        return tmpl.render(messages=messages, add_generation_prompt=False,
                           tools=None, tokenize=False)

    tok = Tokenizer.from_file(
        str(ROOT / "models/hf/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json"))
    eos = 248044

    stream: list[int] = []
    n_traces = 0
    for line in Path(args.traces).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("completion"):
            continue
        text = render(rec)
        stream += tok.encode(text).ids
        stream.append(eos)
        n_traces += 1
    print(f"traces used: {n_traces}, packed tokens: {len(stream)}")
    arr = np.asarray(stream, dtype=np.int32)
    n_blocks = len(arr) // args.seq_len
    trace_blocks = arr[: n_blocks * args.seq_len].reshape(n_blocks, args.seq_len)
    if n_blocks < args.trace_blocks:
        raise SystemExit(f"only {n_blocks} trace blocks available, need {args.trace_blocks}")
    pick = np.linspace(0, n_blocks - 1, args.trace_blocks).astype(int)
    trace_blocks = trace_blocks[pick]

    wiki = np.load(args.wiki)
    wiki_blocks = wiki[: args.wiki_blocks]
    out = np.concatenate([wiki_blocks, trace_blocks], axis=0)
    # deterministic shuffle of block order (mix sources through the stream)
    rng = np.random.default_rng(0)
    out = out[rng.permutation(len(out))]
    np.save(args.out, out.astype(np.int32))
    print(f"wrote {args.out}: {out.shape} (wiki {len(wiki_blocks)} + traces {len(trace_blocks)})")


if __name__ == "__main__":
    main()
