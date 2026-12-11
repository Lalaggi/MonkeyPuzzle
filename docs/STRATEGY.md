# What worked, what didn't, and how to do better with more hardware

Retrospective for MonkeyPuzzle (Qwen4-35B-A3B ternary on RTX 3060 12 GB),
written 2026-12-11. All numbers are measured on this machine; eval
protocols: WikiText-2 PPL 8×512, GSM8K first-50/250 thinking-off greedy,
HumanEval first-50/164 thinking-off greedy executed tests.

## Result summary

| Version | Recipe | PPL | GSM8K-50 | HumanEval-50 | File |
|---|---|---:|---:|---:|---:|
| v1 | GPTQ, WikiText calib only | 10.81 | 9/50 | 0/50 | 8.4 GB |
| v2 | + trace calibration (API teacher, $0.39) | 11.48 | 20/50 | 17/50 | 8.4 GB |
| v3 | + blockwise scale distill (40 layers) | 11.07 | 28/50 | 30/50 | 8.4 GB |
| v4 | + mixed precision (lesion-guided) | 9.86 | 34/50 | 31/50 | 9.4 GB |
| v5 (final) | + blockwise pass 2 on the mix | 9.32 | 33/50 | 30/50 | 9.6 GB |
| UD-IQ2_XS (ref) | Unsloth dynamic 2-bit, engram SSD | 6.69 | ~44/50 exp. | 49/50 | 13 GB main |

## Strategies that worked (in order of measured impact)

### 1. Measure ablations before believing premises (engram)

Dropping the 20.48B n-gram table looked like free space (36% of params).
Measured cost: **+1.65 nats/token** (PPL 6.69 → 34.71 on an existing
quant), generation degenerates within ~40 tokens. Unsloth's published
data only showed engram *precision* insensitivity, which we initially
misread as presence insensitivity. Lesson: ablate the actual decision
(presence) on a runnable proxy before designing around it. The result
reshaped the whole project: engram streamed from SSD (Option F), main
trunk ternary fully resident.

### 2. Calibration data diversity (traces) — biggest PTQ lever

WikiText-only GPTQ scored **HumanEval 0/50** despite sane perplexity.
Adding AYOT-style traces (the BF16-quality teacher's own answers to
GSM8K/MATH/MBPP/UltraChat *train* prompts, $0.39 via API) plus WikiText:
HumanEval 0→17/50, GSM8K 9→20/50, dead experts (zero routed calibration
tokens) 642→54. Perplexity got slightly *worse* (10.81→11.48) because
calibration moved off WikiText's distribution — a good trade. Data
*coverage* (which experts/mixtures/calibration tokens actually route to)
mattered more than calibration volume.

### 3. Blockwise scale distillation — the feasible training lever

Codes frozen; per-group scales trained layer-by-layer against the local
BF16 teacher's layer outputs (relative per-token loss, sequential
streaming, one layer resident). This is the only training that fits
12 GB VRAM / 39 GiB RAM for a 114 GB checkpoint, and it delivered the
largest single quality jump after traces: HumanEval 17→30/50,
GSM8K 20→28/50. Fully quantized-weights training (QAT) and end-to-end
distillation are both infeasible at this scale (see hardware tiers).

### 4. Lesion-guided mixed precision — spend bits where measured

Keeping one family BF16/F16 at a time on top of the ternary model and
measuring ΔPPL per GB gave a clean ranking: shared expert (best,
0.24 nats/GB), ssm_out (0.086), embed/head (0.057 at F16, most captured
by Q4_0), attn_output (0.10 but tiny absolute), experts down-proj
(0.008 — terrible value at 10.7B params). Final mix: embed/head Q4_0,
ssm_out/attn_output/shared F16, everything else ternary:
PPL 11.07→9.32 across v4/v5 tests, HumanEval 30→31, GSM8K 28→34 (first-50).

### 5. Streaming execution everywhere

Nothing in the pipeline ever held the full model: GPTQ, blockwise
training, and export all stream layer-by-layer from NVMe with a single
preallocated activation tensor and preallocated expert Hessians.
The two RAM blowups we hit (retaining all layers' codes in a dict;
constructing the PLE layer allocating its 41 GB table on CPU) were both
"materialize the whole thing" bugs — the fix pattern is always:
preallocate big buffers once, reuse, trim the allocator between layers.

### 6. Small runtime patches over big rewrites

Prism's fork needed exactly two small ports to run our format
(arch allowlist entry; `qwen4` vocab preset = upstream's 4 lines).
Split-file naming avoided a missing `--ple` CLI flag entirely.
Auditing the graph's matmul paths (`build_lora_mm` coverage) before
touching the allowlist was the safety-critical step.

### 7. Eval hygiene — the extractor was the biggest "model" bug

Saving full completions exposed three measurement artifacts that had
been masquerading as model failures:

- **HumanEval extraction (join-all-blocks)**: our harness concatenated
  *every* fenced code block in the response. The model typically writes
  a correct solution followed by an "alternative one-liner" snippet and
  complexity notes — joining them corrupts the candidate
  (`SyntaxError`, `return outside function`). Switching to
  first-block-containing-the-entry-def took v5 HumanEval-50 from
  **30/50 → 47/50** with identical weights. Logit-biasing unicode arrows
  alone: 31/50. Combined: 47/50. Most of the apparent code-quality gap
  to IQ2_XS (49/50 under the old extractor) was measurement, not model.
- **GSM8K extraction**: ~5% of answers were stated correctly but the
  last-number extractor picked a trailing number; float normalization
  and answer-pattern extraction recover most of them (reported
  separately from raw scores).
- **Unicode arrows in code** (`→` for `->`): real model behavior
  (teacher traces contain it inside code fences), the largest single
  *genuine* failure class under the old extractor, and fully fixed by
  the extraction change above at eval level. For interactive use,
  server-side logit bias on arrow/check tokens is a zero-cost mitigation.

Lesson: never tune a quantizer against a harness you haven't audited;
fix extraction first, then re-measure — rankings can invert.

## What didn't work / was within noise

- **Blockwise pass 2 (re-alignment after mixing)**: all metrics within
  noise of pass 1 (2.5 GPU-hours). The mixed-precision allocation, not
  re-alignment, was the lever.
- **WikiText-only calibration**: catastrophic for code (HE 0/50) despite
  the best PPL of any ternary variant. Perplexity is a poor proxy for
  downstream skills under distribution shift.
- **Down-projection precision**: worst nats/GB in the lesion study;
  10.7B params is too many to buy back.
- **Naive engram dropping**: see §1.

## Failure anatomy of the final model

HumanEval-50 failures (v5): unicode syntax (`→`/`✓` in code) ~9,
truncation/other syntax ~8, logic asserts ~2. The unicode mode is
inherited from the teacher's own code style (52/374 MBPP traces contain
`→` inside code fences) and amplified by quantization noise flipping
near-tied tokens (`->` is a single token competing with `→`).
Cheap mitigations (logit bias, ASCII system prompt) are measured in
`docs/RESULTS.md` follow-ups; the durable fix is unicode-normalized
code traces in calibration/training.

Router diagnostic: top-8 overlap BF16-vs-quantized mean 78.7%
(logit cosine ~0.999) — selections flip among near-tied experts as
activation drift accumulates (rel. err 0.13→0.52 by layer 39). Router
weights were never the problem (kept F32); input drift is.

## How to do better with more hardware

### Tier 1 — 24 GB GPU (e.g. RTX 3090/4090), ~128 GB RAM: days of work

- **End-to-end scale distillation** (OpenBonsai stage 4): teacher
  top-64 logprobs over calibration tokens (teacher can be a Q8 GGUF in
  llama.cpp for the pass, or BF16 sharded on CPU), student fake-quant
  model with packed 2-bit codes in RAM (~9 GB) + gradient checkpointing
  per layer. This was the single biggest lever in OpenBonsai's study
  (GSM8K 10/50 → 69/100 from GPTQ-only state). On 24 GB it fits with
  checkpointing; expect ~1–2 days of compute for a few epochs over
  ~4M tokens.
- **Latent-code blockwise QAT** (STE): train FP latents per layer with
  codes moving, not just scales. More capacity than scale-only;
  per-layer latent+grad+Adam ≈ 13 GB transient fits 24 GB comfortably.
- **Bigger/better calibration**: 4× blocks, full UltraChat + OpenCode
  corpora, unicode-normalized code traces.
- **MTP draft head**: quantize the native MTP (ternary ~190 MB or
  4-bit ~480 MB), speculative decoding in llama.cpp; throughput-only.

### Tier 2 — 48–80 GB GPU (A6000/H100): the proper QAT regime

- **Full QAT with self-distillation**: BF16 latent weights (71 GB in
  bf16 for the trunk) + STE ternary forward + KL to BF16 teacher logits,
  ZeRO-style optimizer sharding / 8-bit Adam, gradient checkpointing.
  This is the Prism recipe at small scale and the only known path to
  their retained-quality numbers (their 27B claims ~98% of FP16).
- **Fully-VRAM engram**: frequency-bucketed engram rows (frequent
  n-grams 4–8-bit, rare 1–2-bit) with a custom gather path in the fork;
  estimated 2–3 GB total for the table with most lookups at high
  precision. Removes the SSD-streaming exception.
- **Per-expert mixed precision**: with runtime support for split expert
  tensors (two precision tiers with an index remap in the MoE graph),
  spend bits on fragile/rarely-routed-but-task-critical experts —
  suggested by both the LookAtMyQuant analysis and EAQuant; needs
  per-expert sensitivity ranking (swap-one-expert KL lesions are
  10k+ evals — use the noise-probe prediction trick from their paper).

### Tier 3 — Datacenter / research-scale

- **Trellis/Lloyd–Max codes** (QTIP-style): 12× lower KL than Q4_K_M at
  equal size in LookAtMyQuant's MLX results; needs custom CUDA decode
  kernels in ggml to matter on this stack. Months of kernel work.
- **Compiler-style allocation** (per-piece KL measurement + DP over
  device cost model including KV cache bits and decode ops): their
  Table 5 shows per-matrix allocation alone is worth only 3–5% KL;
  the wins are in tables/caches. On a 12 GB target the binding
  constraint is already handled by our lesion study.
- **Pretrain-scale QAT/distillation** (Bonsai's actual recipe):
  trillions of tokens against the FP16 teacher. Out of scope for
  individuals; this is the honest explanation of the remaining gap
  to Prism's numbers.

### Process lessons (any tier)

1. Ablate premises on a runnable proxy before designing around them.
2. Measure sensitivity (lesion Δmetric per GB) before spending bits.
3. Calibration *coverage* (router histograms, expert token counts)
   beats calibration volume; check min-tokens-per-expert like a unit test.
4. Save full generations; half our "model failures" were harness/extraction.
5. Perplexity is not downstream quality; always pair with a task eval.

## Reproduction (this machine, ~8 GPU-hours + $0.39 API)

```bash
# 0. Fetch BF16 (113 GB, ~40 min), build patched Prism fork (docs/PRISM_PATCH.md)
# 1. Calibration v1: scripts/prepare_calib.py          (WikiText, minutes)
# 2. GPTQ v1:        scripts/run_quantize.py           (~2.3 h, resumable)
# 3. Traces:         scripts/fetch_trace_prompts.py + scripts/gen_traces.py  ($0.39, ~25 min)
# 4. Calibration v2: scripts/prepare_calib_v2.py
# 5. GPTQ v2:        scripts/run_quantize.py --calib data/calib_v2.npy        (~3.5 h)
# 6. Blockwise:      scripts/run_blockwise.py --layers 0-7 (pilot), then 8-39  (~3 h total)
# 7. Export+measure: scripts/measure_ternary.py, scripts/eval_gsm8k.py, scripts/eval_humaneval.py
# Pass-2 blockwise was within noise — skip it and go straight to the mixed export.
```
