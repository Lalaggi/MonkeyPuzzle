# SquishML — MonkeyPuzzle

*MonkeyPuzzle* (Araucaria araucana) is the codename for the quantized
artifact: like a bonsai, but spikier and far less tame. The 35B-A3B MoE
trunk + 20B n-gram engram table does not behave like the dense models
PrismML's Bonsai pipeline was built for.

Goal: make **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`, released 2026-12-04) run
**fully resident in 12 GB of VRAM** (RTX 3060, 12288 MiB) at as high quality as
we can manage, using Bonsai-style ternary (1.58-bit-class) quantization:
per-weight codes in {-1, 0, +1}, one FP16 scale per 128 weights, and a
Hadamard rotation folded into the weights.

Status: **Phase 0 (investigation) complete; decision gate reached.**
Read `docs/FEASIBILITY.md` before anything else. Short version: the *size*
target is achievable, near-BF16 *quality* via post-training quantization
alone on this hardware is not — see the verdict and the options there.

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
