#!/usr/bin/env python3
"""Phase-1 engram ablation + baseline measurement.

Runs, for a reference GGUF (engram on) and its PLE-stripped twin
(engram off), under a local llama.cpp build:
  1. llama-perplexity on WikiText-2 test (8 chunks x 512 tokens)
  2. llama-bench pp512 / tg128
  3. greedy generation smoke tests (raw completion, temp 0)

Outputs JSON + logs under results/<timestamp>/ and prints a summary.

Example:
  python3 scripts/measure_engram.py \
      --bin third_party/llama.cpp/build/bin \
      --model-on models/unsloth-qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
      --model-off models/unsloth-qwen4/Qwen4-35B-A3B-UD-IQ2_XS-noPLE.gguf \
      --wiki data/wikitext-2-raw/wiki.test.raw
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PROMPTS = [
    "The capital of France is",
    "Write a Python function to merge two sorted linked lists.\n",
    "Q: If a train travels 60 miles per hour for 2.5 hours, how far does it go?\nA:",
    "Translate the following English sentence into Turkish: 'The cat sat on the mat.'\nTurkish:",
]


def run(cmd: list[str], log: Path, timeout: int = 1800,
        env_extra: dict | None = None) -> tuple[int, str]:
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    env = {**os.environ, **env_extra} if env_extra else None
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    out = p.stdout + "\n--- stderr ---\n" + p.stderr
    log.write_text(out)
    print(f"  exit={p.returncode} ({time.time() - t0:.1f}s) -> {log}", flush=True)
    return p.returncode, out


def parse_ppl(out: str) -> float | None:
    # llama-perplexity final line looks like:
    #   Final estimate: PPL = 12.3456 +/- 0.12345
    m = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", out)
    return float(m[-1]) if m else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", required=True, help="llama.cpp build/bin dir")
    ap.add_argument("--model-on", required=True, help="GGUF with engram (split shard 1 ok)")
    ap.add_argument("--model-off", default=None,
                    help="PLE-stripped GGUF; default: same file with "
                         "SQUISHML_DISABLE_PLE=1 (patched llama.cpp qwen4exp)")
    ap.add_argument("--wiki", default="data/wikitext-2-raw/wiki.test.raw")
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--ngl", type=int, default=99, help="GPU layers; use 999 for all")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--skip-gen", action="store_true")
    args = ap.parse_args()

    b = Path(args.bin)
    free = ["--load-mode", "mmap", "--lazy-mode", "on",
            "-ot", "per_layer_token_embd=CPU"]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = Path(args.outdir or f"results/engram-ablation-{stamp}")
    outdir.mkdir(parents=True, exist_ok=True)
    results: dict = {"config": vars(args), "started": stamp}

    off_model = args.model_off or args.model_on
    off_env = None if args.model_off else {"SQUISHML_DISABLE_PLE": "1"}
    variants = [
        ("engram_on", args.model_on, free, None),
        ("engram_off", off_model, [], off_env),
    ]
    for name, model, extra, env_extra in variants:
        r: dict = {}
        # perplexity
        rc, out = run([str(b / "llama-perplexity"), "-m", model, "-f", args.wiki,
                       "-c", str(args.ctx), "--chunks", str(args.chunks),
                       "-ngl", str(args.ngl), *extra],
                      outdir / f"{name}-perplexity.log", env_extra=env_extra)
        r["perplexity"] = parse_ppl(out)
        r["perplexity_rc"] = rc
        if not args.skip_bench:
            rc, out = run([str(b / "llama-bench"), "-m", model,
                           "-p", "512", "-n", "128", "-r", "3",
                           "-ngl", str(args.ngl), *extra],
                          outdir / f"{name}-bench.log", env_extra=env_extra)
            r["bench_rc"] = rc
            r["bench_tail"] = out.strip().splitlines()[-5:]
        if not args.skip_gen:
            gens = []
            for i, prompt in enumerate(PROMPTS):
                rc, out = run([str(b / "llama-cli"), "-m", model,
                               "-p", prompt, "-n", "128", "--temp", "0",
                               "-c", "8192", "-ngl", str(args.ngl), *extra],
                              outdir / f"{name}-gen{i}.log", timeout=900,
                              env_extra=env_extra)
                # llama-cli echoes prompt then generation; keep tail after prompt
                gens.append({"prompt": prompt, "rc": rc,
                             "tail": out.strip().splitlines()[-25:]})
            r["generations"] = gens
        results[name] = r

    on, off = results.get("engram_on", {}), results.get("engram_off", {})
    if on.get("perplexity") and off.get("perplexity"):
        results["delta"] = {
            "ppl_on": on["perplexity"], "ppl_off": off["perplexity"],
            "ppl_ratio_off_over_on": off["perplexity"] / on["perplexity"],
            "delta_nll_nats": float(__import__("math").log(
                off["perplexity"] / on["perplexity"])),
        }
    (outdir / "summary.json").write_text(json.dumps(results, indent=2))
    print("\n=== SUMMARY ===")
    print(json.dumps(results.get("delta", {}), indent=2))
    print(f"details: {outdir}")


if __name__ == "__main__":
    main()
