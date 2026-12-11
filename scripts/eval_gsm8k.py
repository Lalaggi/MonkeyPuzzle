#!/usr/bin/env python3
"""GSM8K subset eval against a llama.cpp server (thinking off, greedy).

Usage:
  .venv/bin/python scripts/eval_gsm8k.py --server-bin <bin/llama-server> \
      --model <gguf> [--extra "arg1,arg2"] [--n 50] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq


def gold_number(answer: str) -> str:
    m = re.search(r"####\s*(-?[\d,]*\.?\d+)", answer)
    return m.group(1).replace(",", "") if m else "?"


def extract_number(text: str) -> str | None:
    # last number in the text (after removing #### markers the model may echo)
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace(",", ""))
    return nums[-1] if nums else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--extra", default="", help="comma-separated extra server args")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--parquet", default="/tmp/opencode/gsm8k_test.parquet")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    table = pq.read_table(args.parquet)
    rows = [(q, gold_number(a)) for q, a in
            zip(table.column("question").to_pylist(), table.column("answer").to_pylist())][: args.n]

    port = 18098
    extra = [a for a in args.extra.split(",") if a]
    srv = subprocess.Popen(
        [args.server_bin, "-m", args.model, *extra,
         "-c", "8192", "-np", "1", "--port", str(port)],
        stdout=open("/tmp/opencode/gsm8k-server.log", "w"), stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 900
        up = False
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    if r.status == 200:
                        up = True
                        break
            except Exception:
                time.sleep(5)
        if not up:
            raise RuntimeError("server did not come up; see /tmp/opencode/gsm8k-server.log")
        correct = 0
        results = []
        for i, (q, gold) in enumerate(rows):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": q}],
                    "max_tokens": args.max_tokens, "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                }).encode(),
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    resp = json.loads(r.read())
                text = resp["choices"][0]["message"].get("content") or ""
            except Exception as e:
                text = f"<error {e}>"
            pred = extract_number(text)
            ok = pred is not None and gold.replace(",", "") == pred
            correct += ok
            results.append({"i": i, "gold": gold, "pred": pred, "ok": ok,
                            "text": text[:8000], "text_tail": text[-200:]})
            print(f"{i+1}/{args.n} gold={gold} pred={pred} {'OK' if ok else 'x'} "
                  f"(running {correct}/{i+1})", flush=True)
        summary = {"n": args.n, "correct": correct, "accuracy": correct / args.n}
        print("SUMMARY", summary)
        if args.out:
            Path(args.out).write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except subprocess.TimeoutExpired:
            srv.kill()


if __name__ == "__main__":
    main()
