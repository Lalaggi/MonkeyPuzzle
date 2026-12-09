#!/usr/bin/env python3
"""Generate AYOT teacher traces via the OpenRouter API (closeness objective:
teacher = qwen/qwen4-35b-a3b itself, the original BF16-quality model).

Reads prompts from data/trace_prompts.jsonl, writes data/traces.jsonl
(resumable: completed (source, idx, thinking) keys are skipped).
Hard spend cap from SQUISHML_TRACE_SPEND_CAP_USD (default $3.00);
cost estimated from API usage fields at list prices
(prompt $0.024/M, completion $0.144/M) and generation stops dispatching
new requests when the estimate would exceed the cap.

Setup: copy .env.example to .env and set OPENROUTER_API_KEY.
  .venv/bin/python scripts/gen_traces.py --dry-run     # no API calls
  .venv/bin/python scripts/gen_traces.py --limit 20    # smoke test
  .venv/bin/python scripts/gen_traces.py               # full run
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRICE_PROMPT = 0.024e-6
PRICE_COMPLETION = 0.144e-6


def load_env() -> dict:
    env = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return {**env, **{k: v for k, v in os.environ.items() if k.startswith(("OPENROUTER", "SQUISHML"))}}


class SpendGuard:
    def __init__(self, cap: float):
        self.cap = cap
        self.spent = 0.0
        self.lock = threading.Lock()

    def try_reserve(self, est: float) -> bool:
        with self.lock:
            if self.spent + est > self.cap:
                return False
            self.spent += est
            return True

    def refund(self, est: float, actual: float):
        with self.lock:
            self.spent += actual - est


def call_api(item: dict, base: dict, key: str, model: str) -> dict:
    body = dict(base)
    body["model"] = model
    body["messages"] = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": item["prompt"]},
    ]
    body["temperature"] = 0
    body["max_tokens"] = 1536 if item["thinking"] else 1024
    if item["thinking"]:
        body["reasoning"] = {"effort": "high"}
    else:
        body["reasoning"] = {"enabled": False}
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST")
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(5 * (attempt + 1) * (attempt + 1))
                continue
            raise
        except Exception as e:
            last = e
            time.sleep(5 * (attempt + 1))
    raise last


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts", default=str(ROOT / "data/trace_prompts.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/traces.jsonl"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    env = load_env()
    key = env.get("OPENROUTER_API_KEY", "")
    model = env.get("SQUISHML_TRACE_MODEL", "qwen/qwen4-35b-a3b")
    cap = float(env.get("SQUISHML_TRACE_SPEND_CAP_USD", "3.00"))

    prompts = [json.loads(l) for l in Path(args.prompts).read_text().splitlines() if l.strip()]
    if args.limit:
        prompts = prompts[: args.limit]
    out_path = Path(args.out)
    done = set()
    spent_done = 0.0
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            done.add((d["source"], d["idx"], d["thinking"]))
            spent_done += d.get("cost_est", 0.0)
    todo = [p for p in prompts if (p["source"], p["idx"], p["thinking"]) not in done]
    est_prompt_tokens = sum(len(p["prompt"]) // 4 for p in todo)
    print(f"prompts total={len(prompts)} done={len(done)} todo={len(todo)} "
          f"model={model} cap=${cap:.2f} already_spent=${spent_done:.3f}")
    print(f"rough prompt tokens: {est_prompt_tokens/1e6:.2f}M "
          f"(~${est_prompt_tokens * PRICE_PROMPT:.3f} in prompts; "
          f"completions billed on top, est total << cap)")

    if args.dry_run:
        print("dry-run: no API calls made")
        return
    if not key or "REPLACE_ME" in key:
        raise SystemExit("OPENROUTER_API_KEY missing: copy .env.example to .env and set your key")

    guard = SpendGuard(cap)
    guard.spent = spent_done
    write_lock = threading.Lock()
    n_ok = n_err = 0
    base = {}

    def work(item):
        # rough reserve: prompt est + 1200 completion tokens worst-ish
        est = (len(item["prompt"]) // 4) * PRICE_PROMPT + 1200 * PRICE_COMPLETION
        if not guard.try_reserve(est):
            return ("skip-cap", item, None, est)
        try:
            resp = call_api(item, base, key, model)
        except Exception as e:
            guard.refund(est, 0.0)
            return ("err", item, str(e), est)
        usage = resp.get("usage") or {}
        pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        # prefer the API-reported cost when present (observed ~2x list-price
        # estimate on this route); fall back to list-price arithmetic
        actual = usage.get("cost") or (pt * PRICE_PROMPT + ct * PRICE_COMPLETION)
        guard.refund(est, actual)
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        rec = {
            "source": item["source"], "idx": item["idx"], "thinking": item["thinking"],
            "prompt": item["prompt"],
            "completion": msg.get("content") or "",
            "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
            "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason"),
            "usage": usage, "cost_est": actual, "model": resp.get("model", model),
        }
        return ("ok", rec, None, actual)

    t0 = time.time()
    with open(out_path, "a") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        for status, rec, err, cost in ex.map(work, todo):
            if status == "ok":
                with write_lock:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                n_ok += 1
                if n_ok % 25 == 0:
                    print(f"done {n_ok} err={n_err} spent~${guard.spent:.3f} "
                          f"elapsed={time.time()-t0:.0f}s", flush=True)
            elif status == "err":
                n_err += 1
                print(f"ERR {rec['source']}/{rec['idx']}: {err}", flush=True)
            else:
                print("spend cap reached; stopping dispatch of remaining items "
                      "(in-flight requests may still complete)", flush=True)
                ex.shutdown(wait=False, cancel_futures=True)
                break
    print(f"finished: ok={n_ok} err={n_err} spent~${guard.spent:.3f} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
