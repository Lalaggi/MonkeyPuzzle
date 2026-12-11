#!/usr/bin/env python3
"""HumanEval subset eval (thinking off, greedy) against a llama.cpp server.

Usage:
  .venv/bin/python scripts/eval_humaneval.py --server-bin <bin/llama-server> \
      --model <gguf> --extra="args,csv" [--n 50] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        return "\n".join(blocks)
    return text


def run_candidate(prompt: str, completion: str, test: str, entry: str) -> tuple[bool, str]:
    code = prompt + extract_code(completion) + "\n\n" + test + f"\n\ncheck({entry})\n"
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, timeout=15, env={"PATH": "/usr/bin:/bin",
                                                       "PYTHONDONTWRITEBYTECODE": "1"})
        return p.returncode == 0, (p.stderr.strip().splitlines() or [""])[-1][:200]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)[:200]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--extra", default="")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--parquet", default="data/humaneval_test.parquet")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    table = pq.read_table(args.parquet)
    rows = list(zip(table.column("task_id").to_pylist(), table.column("prompt").to_pylist(),
                    table.column("test").to_pylist(), table.column("entry_point").to_pylist()))[: args.n]

    port = 18097
    extra = [a for a in args.extra.split(",") if a]
    srv = subprocess.Popen(
        [args.server_bin, "-m", args.model, *extra, "-c", "8192", "-np", "1", "--port", str(port)],
        stdout=open("/tmp/opencode/humaneval-server.log", "w"), stderr=subprocess.STDOUT)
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
            raise RuntimeError("server did not come up; see /tmp/opencode/humaneval-server.log")
        passed = 0
        results = []
        for i, (task_id, prompt, test, entry) in enumerate(rows):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": args.max_tokens, "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                }).encode(),
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    text = json.loads(r.read())["choices"][0]["message"].get("content") or ""
            except Exception as e:
                text = f"<error {e}>"
            ok, err = run_candidate(prompt, text, test, entry)
            passed += ok
            results.append({"i": i, "task_id": task_id, "ok": ok, "err": err,
                            "text": text[:8000], "text_tail": text[-300:]})
            print(f"{i+1}/{args.n} {task_id} {'OK' if ok else 'x ' + err[:60]} "
                  f"(running {passed}/{i+1})", flush=True)
        summary = {"n": args.n, "passed": passed, "pass_rate": passed / args.n}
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
