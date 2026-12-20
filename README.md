# SquishML — MonkeyPuzzle

> **Looking for model files?** See [Hugging Face](https://huggingface.co/MonkeyPuzzle/MonkeyPuzzle-Qwen4-35B-PTQ1.0-Ternary) — the GGUF weights and model card live there (no code).
>
> **Looking for code?** You're in the right place: [GitLab](https://gitlab.com/Lalaggi/MonkeyPuzzle) — this repo contains code, docs, and the datasets/calibration tensors under `data/`. No GGUF files, no `.env`; `models/`, `results/`, `runs/` and `third_party/` are gitignored local artefacts.

*MonkeyPuzzle* (Araucaria araucana) is the codename for the quantized
artifact: like a bonsai, but spikier and far less tame. The 35B-A3B MoE
trunk + 20B n-gram engram table does not behave like the dense models
PrismML's Bonsai pipeline was built for.

Goal: make **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`, released 2026-12-04) run
**fully resident in 12 GB of VRAM** (RTX 3060, 12288 MiB) at as high quality as
we can manage, using Bonsai-style ternary (1.58-bit-class) quantization:
per-weight codes in {-1, 0, +1}, one FP16 scale per 128 weights, and a
Hadamard rotation folded into the weights.

Status: **complete** — MonkeyPuzzle v5 (GPTQ ternary + trace calibration +
blockwise scale distillation ×2 + lesion-guided mixed precision) is the final
artifact (`models/monkeypuzzle-35b-a3b-00001-of-00002.gguf`, engram table as
split part 2 via symlink). Headline numbers (RTX 3060): WikiText-2 PPL 9.32
(IQ2_XS: 6.69), GSM8K-250 171/250 with extractor-v2 (156 raw), HumanEval-164
92/164 (56%), ~65–80 tok/s decode, 9.6 GB VRAM delta at 8k context with the
main trunk fully resident (engram table streamed from SSD/CPU, Option F).
Full history and reasoning: `docs/FEASIBILITY.md`, `docs/RESEARCH.md`,
`docs/RESULTS.md`, `docs/DESIGN.md`.

## Running MonkeyPuzzle

Requires the patched PrismML llama.cpp fork (`docs/PRISM_PATCH.md` — two
small patches: `qwen4exp` Hadamard allowlist + `qwen4` vocab preset).
The CUDA build used for all measurements is in
`third_party/prism-llama/build-cuda/bin/`. To rebuild from scratch:
clone PrismML-Eng/llama.cpp (branch `prism`), apply the two patches in
`docs/PRISM_PATCH.md`, then
`cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_CURL=OFF && cmake --build build-cuda -j$(nproc)`.

Artifacts (downloaded into `models/` — weights are hosted on Hugging
Face, not in this repo):

```bash
hf download MonkeyPuzzle/MonkeyPuzzle-Qwen4-35B-PTQ1.0-Ternary --local-dir models
```

This fetches both shards (~20.5 GB total). `results/`, `runs/`
and `third_party/` are likewise local-only (see `.gitignore`), and
eval outputs are summarised in `docs/RESULTS.md`. The datasets and
calibration tensors under `data/` are tracked in this repo — see
`data/README.md` for the provenance of each file and the scripts that
regenerate them.

Artifacts (in `models/`):

- `monkeypuzzle-35b-a3b-00001-of-00002.gguf` — main trunk (PTQ1_0 ternary
  experts/attention + F16 ssm_out/attn_output/shared-expert + Q4_0
  embed/head), 9.6 GB
- `monkeypuzzle-35b-a3b-00002-of-00002.gguf` → symlink to
  `engram-iq4_nl.gguf` — the n-gram embedding table (IQ4_NL, 11.5 GB on
  disk, lazily read from SSD/CPU; see `--lazy-mode`/`-ot` below)

Chat (all main-trunk layers on GPU, 8k context):

```bash
third_party/prism-llama/build-cuda/bin/llama-cli \
  -m models/monkeypuzzle-35b-a3b-00001-of-00002.gguf \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  -ngl 999 -c 8192
```

Server (OpenAI-compatible API at http://127.0.0.1:8080):

```bash
third_party/prism-llama/build-cuda/bin/llama-server \
  -m models/monkeypuzzle-35b-a3b-00001-of-00002.gguf \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  -ngl 999 -c 8192 -np 1 --port 8080
```

Notes: `-ot per_layer_token_embd=CPU` keeps the engram table off VRAM
(Option F — the one deliberate exception to "fully in VRAM"; removing it
without the override loads 11.5 GB of table and will OOM). Sampling:
thinking mode `temp 1.0, top_p 0.95, top_k 20, min_p 0`; non-thinking
`temp 0.7, top_p 0.80, presence_penalty 1.5`. VRAM at 32k context is
~10.1 GB delta — fits, but exits less headroom for the desktop compositor.

## Layout

| Path | What |
|---|---|
| `GOALS.md` | What success looks like, in measurable terms |
| `TASKS.md` | Phased task list with exit criteria |
| `docs/RESEARCH.md` | What we verified about the model, Bonsai, OpenBonsai, Unsloth, llama.cpp |
| `docs/DESIGN.md` | Proposed design (formats, runtime changes, quantizer, training) |
| `docs/FEASIBILITY.md` | Honest verdict + decision gate for the user |
| `scripts/budget.py` | VRAM/size budget calculator (reproduces the numbers in the docs) |
| `scripts/param_counts.py` | Exact per-category parameter counts from HF safetensors headers |
| `src/squishml/ternary.py` | Prototype: Hadamard rotation, ternary RTN, PTQ1_0 codec (numpy) |
| `tests/` | Tests for the prototype (run: `python3 -m pytest tests -q` or `python3 tests/test_ternary.py`) |
| `third_party/` | Research clones (OpenBonsai, Prism llama.cpp fork, upstream llama.cpp). Not our code. |

## Hardware (this machine, verified 2026-12-09)

- GPU: RTX 3060, 12288 MiB, compute cap 8.6, driver 620.85.02
- CPU: Ryzen 7 3700X, 16 threads; RAM 39 GiB (+27 GiB swap); disk 414 GB free
- Toolchain: CUDA 13.5, gcc 16, cmake 4.5, Python 3.14 (system), `uv` available
  (no torch installed yet — Phase 1 sets up a venv)

## Key numbers (details in `docs/RESEARCH.md` / `scripts/budget.py`)

- Total model: 56.82B params BF16 = 113.6 GB. Headline "35B" excludes the
  20.48B n-gram embedding table ("engram"), the 0.86B MTP head, and the
  0.45B vision tower.
- Text-only ternary (drop engram + vision, keep MTP), PTQ1_0 @1.75 bpw:
  **7.85 GB** of weights → fits 12 GB with KV cache + overhead at moderate context.
- Q2_0 (upstream group-64, 2.25 bpw) same set: **10.10 GB** → borderline.
- 1-bit-class (~1.125 bpw): **~5.0 GB** → comfortable, worse quality.

## License

Apache-2.0 — see [LICENSE](LICENSE). The vendored OpenBonsai code under
`src/openbonsai/` is also Apache-2.0 (see `src/openbonsai/NOTICE.vendored`).
