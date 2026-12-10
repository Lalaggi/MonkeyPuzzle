#!/usr/bin/env python3
"""Sensitivity lesion study: export v3 variants with one tensor family kept
precise (F16 from BF16), measure WikiText-2 PPL for each.

Variants:
  embedhead  token_embd.weight + output.weight precise
  ssmout     *ssm_out.weight precise (all linear layers)
  downmid    blk.13-23 ffn_down_exps precise
  attnout    *attn_output.weight precise
Baseline (v3, all ternary): PPL 11.067.
Variant GGUFs are deleted after measurement (logs retained in runs/).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv/bin/python")
BIN = ROOT / "third_party/prism-llama/build-cuda/bin"
REF = "models/unsloth-qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
WIKI = "data/wikitext-2-raw/wiki.test.raw"
ENV = {**os.environ, "PYTHONPATH": "src"}


def run(cmd, log_name, timeout=1800):
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=ENV, cwd=ROOT)
    out = p.stdout + "\n--- stderr ---\n" + p.stderr
    (ROOT / "runs" / log_name).write_text(out)
    print(f"  exit={p.returncode}", flush=True)
    return p.returncode, out


def export(variant: str, keep_patterns: list[str], verify: bool = False):
    out = f"models/lesion-{variant}-00001-of-00002.gguf"
    cmd = [PY, "-u", "-m", "squishml.export_gguf",
           "--checkpoint", "models/hf/Qwen4-35B-A3B", "--reference", REF,
           "--out", out, "--mode", "ternary", "--state-dir", "runs/monkeypuzzle-v3",
           "--engram-split"]
    for pat in keep_patterns:
        cmd += ["--keep-precise", pat]
    if verify:
        cmd.append("--verify")
    rc, _ = run(cmd, f"lesion-{variant}-export.log")
    if rc != 0:
        raise RuntimeError(f"export {variant} failed (see runs/lesion-{variant}-export.log)")
    # engram part 2 symlink (shared canonical file)
    link = ROOT / f"models/lesion-{variant}-00002-of-00002.gguf"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to("engram-iq4_nl.gguf")
    return out


def perplexity(model: str, ngl: str = "999") -> float | None:
    cmd = [str(BIN / "llama-perplexity"), "-m", model,
           "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
           "-f", WIKI, "-c", "512", "--chunks", "8", "-ngl", ngl]
    rc, out = run(cmd, f"lesion-ppl-{Path(model).name}.log")
    m = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", out)
    return float(m[-1]) if m else None


def main():
    variants = [
        ("embedhead", ["token_embd.weight", "output.weight"], "999", True),
        ("ssmout", ["*ssm_out.weight"], "999", False),
        ("downmid", [f"blk.{i}.ffn_down_exps.weight" for i in range(13, 24)], "30", False),
        ("attnout", ["*attn_output.weight"], "999", False),
    ]
    print("baseline v3 PPL: 11.067")
    for name, pats, ngl, verify in variants:
        model = export(name, pats, verify=verify)
        ppl = perplexity(model, ngl)
        size = Path(ROOT / model).stat().st_size / 1e9
        print(f"RESULT {name}: PPL={ppl} file={size:.2f}GB ngl={ngl}", flush=True)
        Path(ROOT / model).unlink()
        (ROOT / f"models/lesion-{name}-00002-of-00002.gguf").unlink(missing_ok=True)
    print("LESION_STUDY_DONE")


if __name__ == "__main__":
    main()
