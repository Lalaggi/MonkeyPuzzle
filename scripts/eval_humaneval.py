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


def extract_code(text: str, entry: str | None = None, first_def: bool = False) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    if first_def and blocks:
        if entry:
            for b in blocks:
                if f"def {entry}" in b:
                    return b
        return blocks[0]
    if blocks:
        return "\n".join(blocks)
    return text


def sanitize_unicode(code: str) -> str:
    return (code.replace("→", "->").replace("←", "<-")
            .replace("✓", "").replace("×", "*"))


def run_candidate(prompt: str, completion: str, test: str, entry: str,
                  sanitize: bool = False, first_def: bool = False) -> tuple[bool, str]:
    extracted = extract_code(completion, entry, first_def=first_def)
    if sanitize:
        extracted = sanitize_unicode(extracted)
    code = prompt + extracted + "\n\n" + test + f"\n\ncheck({entry})\n"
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
    ap.add_argument("--sanitize", action="store_true",
                    help="diagnostic: replace unicode arrows/checks in extracted code")
    ap.add_argument("--extract-first", action="store_true",
                    help="diagnostic: extract first code block containing the entry def")
    ap.add_argument("--system-ascii", action="store_true",
                    help="diagnostic: prepend ASCII-only code system instruction")
    ap.add_argument("--logit-bias-unicode", action="store_true",
                    help="diagnostic: logit-bias -100 on unicode arrow/check tokens")
    args = ap.parse_args()

    logit_bias = None
    if args.logit_bias_unicode:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file("models/hf/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json")
        logit_bias = {}
        for ch in ("→", "←", "✓"):
            for tid in tok.encode(ch).ids:
                logit_bias[str(tid)] = -100.0
        print(f"logit_bias tokens: {logit_bias}")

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
            messages = []
            if args.system_ascii:
                messages.append({"role": "system", "content":
                                 "Write plain ASCII code only. Use -> for arrows. "
                                 "Output only a single python code block containing "
                                 "the completed function, with no explanations."})
            messages.append({"role": "user", "content": prompt})
            body = {
                "messages": messages,
                "max_tokens": args.max_tokens, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if logit_bias:
                body["logit_bias"] = logit_bias
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    text = json.loads(r.read())["choices"][0]["message"].get("content") or ""
            except Exception as e:
                text = f"<error {e}>"
            ok, err = run_candidate(prompt, text, test, entry,
                                    sanitize=args.sanitize, first_def=args.extract_first)
            passed += ok
            extracted = extract_code(text, entry, first_def=args.extract_first)
            if args.sanitize:
                extracted = sanitize_unicode(extracted)
            results.append({"i": i, "task_id": task_id, "ok": ok, "err": err,
                            "text": text, "extracted_code": extracted,
                            "text_tail": text[-300:]})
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
