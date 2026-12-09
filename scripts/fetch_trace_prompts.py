#!/usr/bin/env python3
"""Fetch trace-generation prompts (train splits only) -> data/trace_prompts.jsonl.

Sources (deterministic sampling, seed 0):
  gsm8k     train parquet, 1000 shuffled (700 thinking-on / 300 off)
  math      Hendrycks MATH train (all subjects), 500 shuffled (on)
  mbpp      full train, all 374 (half on / half off)
  ultrachat rows API spaced samples, 500 (off)
  opcode    OpenCodeInstruct rows API spaced samples, 600 (300 on / 300 off)

Test splits are never touched (calibration/eval hygiene, cf. OpenBonsai).
"""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/trace_prompts.jsonl"
SEED = 0


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size == 0:
        print(f"download {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def rows_api(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    import time
    url = (f"https://datasets-server.huggingface.co/rows?dataset={dataset}"
           f"&config={config}&split={split}&offset={offset}&length={length}")
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = json.loads(r.read())
            return [row["row"] for row in data["rows"]]
        except Exception as e:  # 429 etc: back off
            last = e
            time.sleep(10 * (attempt + 1) * (attempt + 1))
    raise last


def main():
    rng = random.Random(SEED)
    items: list[dict] = []

    def add(source, prompts, thinking_flags):
        for i, (prompt, thinking) in enumerate(zip(prompts, thinking_flags)):
            items.append({"source": source, "idx": i, "prompt": prompt,
                          "thinking": bool(thinking)})
        print(f"{source}: {len(prompts)}")

    # GSM8K train
    p = download("https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet",
                 ROOT / "data/prompts/gsm8k_train.parquet")
    qs = pq.read_table(p).column("question").to_pylist()
    rng.shuffle(qs)
    qs = qs[:1000]
    add("gsm8k", qs, [i < 700 for i in range(len(qs))])

    # MATH train (all subjects)
    subjects = ["algebra", "counting_and_probability", "geometry",
                "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
    qs = []
    for s in subjects:
        p = download(f"https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/main/{s}/train-00000-of-00001.parquet",
                     ROOT / f"data/prompts/math_{s}_train.parquet")
        qs += pq.read_table(p).column("problem").to_pylist()
    rng.shuffle(qs)
    qs = qs[:500]
    add("math", qs, [True] * len(qs))

    # MBPP train
    p = download("https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/main/full/train-00000-of-00001.parquet",
                 ROOT / "data/prompts/mbpp_train.parquet")
    t = pq.read_table(p)
    col = "text" if "text" in t.column_names else t.column_names[0]
    qs = t.column(col).to_pylist()
    add("mbpp", qs, [i % 2 == 0 for i in range(len(qs))])

    # UltraChat prompts via rows API (batched blocks at spaced offsets;
    # start at 10000 to stay clear of common eval slices)
    qs = []
    for off in range(10000, 30000, 4000):
        for row in rows_api("HuggingFaceH4/ultrachat_200k", "default", "train_sft", off, 100):
            qs.append(row["prompt"])
    add("ultrachat", qs[:500], [False] * min(500, len(qs)))

    # OpenCodeInstruct prompts via rows API (batched blocks, spaced).
    # The dataset is not indexed by datasets-server as of writing; skip
    # gracefully if unavailable (MBPP covers code prompts).
    try:
        qs = []
        for off in range(0, 600000, 100000):
            for row in rows_api("nvidia/OpenCodeInstruct", "default", "train", off, 100):
                qs.append(row["input"])
        qs = qs[:600]
        add("opcode", qs, [i < 300 for i in range(len(qs))])
    except Exception as e:
        print(f"opcode skipped ({type(e).__name__}: {e})")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {OUT}: {len(items)} prompts")


if __name__ == "__main__":
    main()
