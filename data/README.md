# data/ — datasets and calibration tensors

Everything in this directory is tracked in git (only the redundant
`wikitext-2-raw-v1.zip` source archive is ignored; the extracted text
files next to it are the tracked copies). `docs/RESULTS.md` and
`docs/STRATEGY.md` reference these files; this table records where
each one came from and how to regenerate it.

| File | Provenance / regeneration |
|---|---|
| `trace_prompts.jsonl`, `prompts/*.parquet` | `scripts/fetch_trace_prompts.py` — public train splits (GSM8K, MATH, MBPP, UltraChat) from Hugging Face |
| `traces.jsonl` | `scripts/gen_traces.py` — teacher traces from `qwen/qwen4-35b-a3b` via the OpenRouter API (needs `OPENROUTER_API_KEY` in `.env`; the committed run cost $0.39 — see `docs/RESULTS.md`). Resumable; `--dry-run`/`--limit` for smoke tests |
| `wikitext-2-raw/wiki.{train,valid,test}.raw` | WikiText-2 raw splits; consumed by `scripts/prepare_calib.py` (`--text`) and the `scripts/measure_*.py` scripts (`--wiki`) |
| `calib_wikitext.npy` | `scripts/prepare_calib.py` (WikiText calibration blocks; tokenizer defaults to `models/hf/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json` from the base-model download). Input to calibration v2 |
| `calib_v2.npy` | `scripts/prepare_calib_v2.py` — 96 WikiText + 160 trace blocks from `calib_wikitext.npy` and `traces.jsonl` (Phase 5a in `docs/RESULTS.md`) |
| `tokenizer.json` | Copy of the Qwen4 `tokenizer-compat/tokenizer.json` from the base model (`models/hf/Qwen4-35B-A3B/...`); used by `scripts/eval_humaneval.py` |
| `gsm8k_test.parquet`, `humaneval_test.parquet` | Public GSM8K / HumanEval test splits converted to parquet for `scripts/eval_gsm8k.py` / `scripts/eval_humaneval.py` (pass `--parquet data/gsm8k_test.parquet` to the former) |

Model weights (`models/`), eval outputs (`results/`), and run logs
(`runs/`) remain local-only — weights are on Hugging Face (see the
repo README) and eval numbers are summarised in `docs/RESULTS.md`, so
the results are readable without re-running anything.
