#!/usr/bin/env python3
"""Measure a MonkeyPuzzle ternary GGUF in the Prism fork (CUDA):
bench, WikiText-2 perplexity, generation smoke, and peak VRAM with the
model fully loaded in a server (all layers on GPU, ctx 8192/32768).

Usage:
  .venv/bin/python scripts/measure_ternary.py \
      --bin third_party/prism-llama/build-cuda/bin \
      --model models/monkeypuzzle-35b-a3b-ternary.gguf \
      --ple models/unsloth-qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

PROMPTS = [
    "The capital of France is",
    "Write a Python function to merge two sorted linked lists.\n",
    "Q: If a train travels 60 miles per hour for 2.5 hours, how far does it go?\nA:",
]


def run(cmd, log: Path, timeout=3600):
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = p.stdout + "\n--- stderr ---\n" + p.stderr
    log.write_text(out)
    print(f"  exit={p.returncode} ({time.time()-t0:.0f}s)", flush=True)
    return p.returncode, out


def gpu_mem() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip()
    return int(out)  # MiB


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ple", default=None)
    ap.add_argument("--wiki", default="data/wikitext-2-raw/wiki.test.raw")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512)
    args = ap.parse_args()

    b = Path(args.bin)
    free = ["--load-mode", "mmap", "--lazy-mode", "on",
            "-ot", "per_layer_token_embd=CPU"]
    ple_args = ["--ple", args.ple] if args.ple else []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = Path(args.outdir or f"results/ternary-{stamp}")
    outdir.mkdir(parents=True, exist_ok=True)
    results: dict = {"config": vars(args), "started": stamp}
    base_vram = gpu_mem()
    results["base_vram_mib"] = base_vram

    rc, out = run([str(b / "llama-bench"), "-m", args.model, *ple_args,
                   "-p", "512", "-n", "128", "-r", "3", "-ngl", "999", *free],
                  outdir / "bench.log")
    results["bench_rc"] = rc
    results["bench_tail"] = out.strip().splitlines()[-6:]

    rc, out = run([str(b / "llama-perplexity"), "-m", args.model, *ple_args,
                   "-f", args.wiki, "-c", str(args.ctx), "--chunks", str(args.chunks),
                   "-ngl", "999", *free], outdir / "perplexity.log")
    m = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", out)
    results["perplexity"] = float(m[-1]) if m else None
    results["perplexity_rc"] = rc

    gens = []
    for i, prompt in enumerate(PROMPTS):
        rc, out = run([str(b / "llama-cli"), "-m", args.model, *ple_args, *free,
                       "-p", prompt, "-n", "256", "--temp", "0",
                       "-c", "8192", "-ngl", "999"],
                      outdir / f"gen{i}.log", timeout=900)
        gens.append({"prompt": prompt, "rc": rc,
                     "tail": out.strip().splitlines()[-30:]})
    results["generations"] = gens

    # peak VRAM with server loaded at ctx 8192 (then 32768)
    for ctx in (8192, 32768):
        port = 18099
        srv = subprocess.Popen(
            [str(b / "llama-server"), "-m", args.model, *ple_args, *free,
             "-c", str(ctx), "-ngl", "999", "-np", "1", "--port", str(port)],
            stdout=open(outdir / f"server{ctx}.log", "w"), stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 600
            up = False
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                        if r.status == 200:
                            up = True
                            break
                except Exception:
                    time.sleep(5)
            peak = gpu_mem() if up else None
            results[f"server_ctx{ctx}"] = {"up": up, "vram_mib": peak,
                                           "delta_mib": (peak - base_vram) if peak else None}
            if up:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/completions",
                    data=json.dumps({"prompt": "The capital of France is",
                                     "max_tokens": 16, "temperature": 0}).encode(),
                    headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=300) as r:
                        results[f"server_ctx{ctx}"]["completion"] = json.loads(r.read())["choices"][0]["text"][:200]
                except Exception as e:
                    results[f"server_ctx{ctx}"]["completion_error"] = str(e)
                results[f"server_ctx{ctx}"]["vram_after_gen_mib"] = gpu_mem()
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=30)
            except subprocess.TimeoutExpired:
                srv.kill()

    (outdir / "summary.json").write_text(json.dumps(results, indent=2))
    print("\n=== SUMMARY ===")
    print(json.dumps({k: results.get(k) for k in
                      ("perplexity", "bench_tail", "server_ctx8192", "server_ctx32768")}, indent=2))
    print("details:", outdir)


if __name__ == "__main__":
    main()
