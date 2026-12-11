# Results

## Phase 1 — Engram ablation (2026-12-09)

Setup: Unsloth `UD-IQ2_XS` GGUF (main 12.95 GB + IQ4_NL engram 11.52 GB),
upstream llama.cpp b756aea7 (local build, CUDA), `-ngl 30` (main shard
alone exceeds VRAM at `-ngl 99`), engram via
`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`.
Engram-off: same file/weights with `SQUISHML_DISABLE_PLE=1` in a locally
patched `qwen4exp` loader (PLE metadata ignored; loader tensor-count
check relaxed for this run only). WikiText-2 test, `llama-perplexity`
8 chunks × 512 tokens. Raw logs: `results/engram-ablation-20261209-103012/`.

| Variant | WikiText-2 PPL (8×512) | pp512 (t/s) | tg128 (t/s) |
|---|---:|---:|---:|
| Engram on | **6.69** | 876 ± 29 | 29.3 ± 0.2 |
| Engram off | **34.71** | 868 ± 87 | 26.6 ± 0.7 |

- ΔNLL = ln(34.71/6.69) = **+1.65 nats/token** from dropping the engram.
- Generation: engram-on answers cleanly (code prompt → structured plan
  + solution). Engram-off starts coherently, then degenerates into token
  salad within ~40 tokens on the same prompt at temperature 0.
- Speed cost of the engram (streamed from SSD/CPU) is small:
  tg 29.3 → 26.6 t/s when removed (noise-level pp difference).

### Interpretation

1. The engram is **not** a minor garnish. Removing it shifts layer-1+
   hidden states far outside the distribution later layers were trained
   on. Unsloth's published numbers only show engram *precision*
   (Q8 vs IQ4_NL) is unimportant; engram *presence* is worth ~1.65 nats
   here — an order of magnitude more than the IQ2_XS quantization itself
   costs vs BF16 (their KLD 0.16 ≈ +0.16 nats-ish scale).
2. PTQ (GPTQ) quantizing toward a PLE-off reference would faithfully
   reproduce this degraded function in ternary form (PPL ~35 class).
   GPTQ's objective preserves the reference layer functions; it does
   not retrain them to be PLE-off-optimal. Recovery would require
   actual training (blockwise/end-to-end distillation toward the
   PLE-on teacher), whose success on this hardware is unproven.
3. Therefore the earlier plan "drop engram, ternary main, PTQ-only"
   predicts a poor model. Revised options are in `docs/FEASIBILITY.md`
   addendum (2026-12-09).

## Phase 2 — Precise-mode exporter validation (2026-12-09)

`models/monkeypuzzle-precise-f16.gguf` (70.1 GB, all-F16/F32 export of the
BF16 checkpoint, no MTP/vision/engram-table) compared tensor-by-tensor
against Unsloth UD-IQ2_XS main shard (`scripts/compare_precise.py`):

| Tensor family | Result |
|---|---|
| All norms (154 tensors: hc, attn q/k, indexer, ple, ssm, output) | **bit-exact** (rel err 0.0000) |
| ssm_a / ssm_dt / ssm_conv1d (30 layers) | bit-exact |
| indexer q/k proj, ple key/value | bit-exact |
| attn_q/k/v/output, ssm_out, output.weight | rel err 0.021–0.028 = reference Q6_K noise |
| token_embd | 0.078 = reference IQ4_NL noise |
| hc_*_up | 0.028 median = Q6_K noise |
| experts gate/up (IQ2_XS ref) | 0.33; down (IQ2_S) 0.26 = reference quant noise (split correct) |
| merged-vs-separate (attn_qkv_gate, ssm_beta_alpha, hc_down_inject) | match at reference quant noise (custom concat check) |

Conclusion: exporter layout, V-head tiling, ssm_out column tiling
(precise mode), norm +1 transforms, indexer split, and expert gate/up
split are all correct. The separate-tensor layout (vs converter merged
tensors) is byte-equivalent in content to the reference.

## Phase 4 — MonkeyPuzzle v1 ternary (2026-12-09)

Artifact: `models/monkeypuzzle-35b-a3b-ternary-00001-of-00002.gguf`
(8,439,100,832 B, sha256 `c2a43e0520bdc2d592ba15718a9af773830088b9eebb15df0a1c0a0b76179db2`
for the non-split export; split re-export is byte-identical except split KVs)
+ `...-00002-of-00002.gguf` (IQ4_NL engram shard, streamed from SSD/CPU).
Export verified: 1021/1021 tensors round-trip vs streaming GPTQ state.
Quantizer stats (40 layers): rel-MSE 0.23–0.30 by family; Hessian-weighted
error mean 0.01 (attn_q/z) to 0.096 (experts down, peaked mid-network);
642 expert-matrices (3.1%) used identity-Hessian fallback (zero routed
calibration tokens on WikiText-2), concentrated in later layers.

Runtime: patched Prism fork (arch allowlist + qwen4 vocab preset),
CUDA, all layers on GPU (`results/ternary-20261209-144550/`):

| Metric | MonkeyPuzzle v1 (ternary) | UD-IQ2_XS (partial offload) |
|---|---:|---:|
| WikiText-2 PPL (8×512, engram on) | **10.81** | 6.69 |
| pp512 | 1326 t/s | 876 t/s |
| tg128 | 80.4 t/s | 29.3 t/s |
| VRAM delta @ ctx 8192 (server) | 8474 MiB | — (does not fit fully) |
| VRAM delta @ ctx 32768 | 9080 MiB | — |

Generation: locally coherent, but thinking-mode reasoning loops
(repeats the same sentence/answer without progressing) on code and
math prompts — the known GPTQ-only failure mode (cf. OpenBonsai
generic-calibration ablation). Trivial factual prompts answer correctly.

Conclusion: v1 meets the fit/speed goals with room to spare
(~3.4 GiB headroom at 8k ctx), at a significant quality cost vs BF16.
Quality recovery paths (traces recalibration, blockwise scale
distillation, targeted mixed precision) are Phase-5 items gated on
these numbers.

### GSM8K subset (thinking off, greedy, first 50 test problems)

| Model | GSM8K-50 |
|---|---:|
| MonkeyPuzzle v1 (ternary PTQ-only) | **6/50 raw, 9/50 float-normalized (18%)** |
| BF16 reference (expected, Qwen4 suite) | ~44/50 (Unsloth 300-question suite: 95.3% BF16 overall) |
| UD-IQ2_XS (Unsloth suite, thinking on) | 93.8% overall accuracy (different protocol) |

(`results/monkeypuzzle-v1-gsm8k50.json`; raw extractor misses trailing
"." in numbers, hence the normalized rescore.) Math/code reasoning is
the known GPTQ-only casualty (OpenBonsai's generic-calibration ablation
shows the same pattern). v1 is a coherent, fast chat model with weak
multi-step reasoning — not yet useful for the agentic coding the base
model is built for.

## Phase 5a — Traces recalibration, MonkeyPuzzle v2 (2026-12-09)

Calibration v2 (`data/calib_v2.npy`, 256 blocks = 96 WikiText + 160 traces;
traces generated via OpenRouter `qwen/qwen4-35b-a3b` teacher, 2,374 prompts
from GSM8K/MATH/MBPP/UltraChat train splits, **$0.39 total API cost**).
Full GPTQ rerun (8093s in v1; v2 similar with resume after a reboot at
layer 25/40). Expert identity-Hessian fallbacks: **642 (v1) → 54 (v2)**.

| Metric | v1 (WikiText-only) | v2 (traces) | UD-IQ2_XS |
|---|---:|---:|---:|
| WikiText-2 PPL (8×512) | 10.81 | 11.48 | 6.69 |
| GSM8K-50 thinking-off (float-norm.) | 9/50 (18%) | **20/50 (40%)** | ~44/50 expected |
| pp512 / tg128 (RTX 3060) | 1326 / 80.4 t/s | 1304 / 79.5 t/s | 876 / 29.3 (partial offload) |
| VRAM delta @8k / @32k ctx | 8474 / 9080 MiB | 8474 / 9080 MiB | does not fully fit |
| Thinking-mode generation | loops/repeats | completes reasoning, structured answers (code still has small bugs) | clean |

Artifact: `models/monkeypuzzle-v2-35b-a3b-ternary-00001-of-00002.gguf`
(8,439,100,832 B, sha256 `f50647a3a58c60460bf21a2477a6223f268d241c655ab567276198795bb21fc1`)
+ engram part 2 (shared with v1). Export verified 1021/1021 tensors.

### HumanEval-50 (thinking off, greedy, first 50 problems, executed tests)

| Model | HumanEval-50 |
|---|---:|
| MonkeyPuzzle v1 (WikiText-only PTQ) | **0/50** |
| MonkeyPuzzle v2 (traces PTQ) | **17/50 (34%)** |
| UD-IQ2_XS (upstream llama.cpp, engram on) | 49/50 (98%) |

Interpretation: calibration data diversity is the dominant PTQ lever
(more than doubling GSM8K, fixing thinking loops, eliminating dead
experts), at a small WikiText-PPL cost. Remaining gap vs BF16/IQ2 is
the PTQ method ceiling — next lever is blockwise scale distillation
(pinned Phase 5b), which trains scales per layer against the local
BF16 teacher (no API activations needed).

## Phase 5b pilot — Blockwise scale distillation, layers 0–7 (2026-12-10)

Codes frozen from v2; per-group scales trained per layer vs local BF16
teacher layer outputs (relative per-token loss, 150 steps/layer, batch 2,
lr 3e-3 cosine). Per-layer relative loss reductions: L0 −34%, L1 −30%,
L2 −11%, L3 −7%, L4 −10%, L5 −23% (first5→last5 means vary), L6 −10%, L7 −8%.

Hybrid artifact (refined 0–7 + v2 states elsewhere), measured vs v2:

| Metric | v2 | v3-pilot (8 layers) |
|---|---:|---:|
| WikiText-2 PPL | 11.48 | **11.35** |
| GSM8K-50 (float-norm.) | 20/50 | **25/50** |
| HumanEval-50 | 17/50 | **19/50** |

All three metrics improve from refining 1/5 of layers. Full 40-layer
run launched from pilot states (layers 8–39 trained, 0–7 passed through
their refined states), output `runs/monkeypuzzle-v3`.

## Phase 5b — Full blockwise scale distillation, MonkeyPuzzle v3 (2026-12-10)

All 40 layers trained (150 steps/layer, lr 3e-3 cosine, batch 2, relative
per-token loss vs local BF16 teacher layer, codes frozen). Artifact:
`models/monkeypuzzle-v3-35b-a3b-ternary-00001-of-00002.gguf` (verified
1021/1021), engram part 2 shared (`models/engram-iq4_nl.gguf` via symlink).

| Metric | v1 PTQ | v2 traces PTQ | v3pilot (8L blockwise) | **v3 full blockwise** | UD-IQ2_XS |
|---|---:|---:|---:|---:|---:|
| WikiText-2 PPL | 10.81 | 11.48 | 11.35 | **11.07** | 6.69 |
| GSM8K-50 (float-norm.) | 9/50 | 20/50 | 25/50 | **28/50** | ~44/50 expected |
| HumanEval-50 | 0/50 | 17/50 | 19/50 | **30/50** | 49/50 |
| pp512 / tg128 | 1326/80 | 1304/80 | 1260/74 | 1323/80 | 876/29 (partial) |
| VRAM @8k ctx (server delta) | 8474 MiB | 8474 MiB | — | 8473 MiB | does not fit fully |

Blockwise scale training is the single biggest quality lever after
calibration data (HumanEval 17→30). Remaining gap to IQ2_XS/BF16 is
the PTQ+scale-only ceiling (codes never move; see sensitivity study).

### Sensitivity lesion study (on v3, WikiText-2 PPL, baseline 11.067)

One family kept precise (F16 from BF16) at a time; ΔNLL and size cost:

| Family kept precise | PPL | ΔNLL | Δsize | nats/GB |
|---|---:|---:|---:|---:|
| embed + head (F16) | 9.975 | −0.104 | +1.81 GB | 0.057 |
| ssm_out (all DeltaNet) | 10.646 | −0.039 | +0.45 GB | 0.086 |
| attn_output (all full-attn) | 10.906 | −0.015 | +0.15 GB | 0.10 |
| experts down, layers 13–23 | 10.631 | −0.040 | +5.25 GB | 0.008 |

Verdict: embed/head and ssm_out/attn_output are worth mixed precision;
down-projections are not (too many params). v4 candidate: embed/head
Q4_0 (+0.35 GB, capturing most of the F16 gain), ssm_out + attn_output
F16 (+0.60 GB). Expected PPL ≈ 10.0–10.3 at ~9.4 GB file.

v4 measured: PPL **9.86**, GSM8K-50 **30/50 raw (34 normalized)**,
HumanEval-50 **31/50**, file 9.39 GB, VRAM delta @8k 9209 MiB.

Addendum lesion (on top of v4 recipe): **shared expert precise (F16)**
→ PPL **9.36** (ΔNLL −0.052 for +0.22 GB — best nats/GB of any lesion),
GSM8K 34/50 raw, HumanEval 29/50 (flat vs v4 within noise). Adopted
into the final mix. Embed/head Q4_K/IQ4_NL quantizers are not
implemented in gguf-py (dequantize only) — grafting via llama-quantize
sidecar or a numpy port remains an option, expected gain small
(~0.01–0.03 nats) over Q4_0.

### v4 mixed-precision candidate (2026-12-10)

v3 states + embed/head Q4_0 + ssm_out/attn_output F16 (9.39 GB file):
PPL **9.86**, GSM8K-50 **30/50 raw (34 float-normalized)**, HumanEval-50
**31/50**, VRAM delta @8k 9209 MiB. Best candidate so far on every metric.

### External advice review (2026-12-10, from another LLM)

Checked against our actual pipeline:

- *MoE calibration imbalance / dead experts*: **already addressed** —
  traces cut identity fallbacks 642→54. Remaining long tail exists.
- *Router quantized?*: **No** — router kept F32 precise from the start.
  Routing drift via quantized-prefix inputs remains possible; measuring
  top-8 overlap FP-vs-quantized is a cheap queued diagnostic.
- *GDN plumbing quantized?*: **No** — decay/gating/conv/norms/indexer all
  precise; only in_proj_qkv/z/out ternary. Already as advised.
- *Fixed ternary threshold*: **No** — GPTQ searches delta/scale per group
  (least-squares grid) during column walk. Group-128 is format-fixed for
  PTQ1_0; group-64 down-projections would need Q2_0 tensors (possible,
  but lesion showed down-proj precision buys little per GB).
- *Rotation per expert*: **No** — one shared sign vector per width +
  shared Hadamard grid for all experts (Prism layout), as advised.
- *Quiet/fragile experts need more bits*: **plausible but untested here**;
  per-expert mixed precision inside fused expert tensors is not
  representable in stock GGUF/llama.cpp (one type per tensor), so
  practical granularity is per-family/per-layer. Shared expert precise
  is cheap (+~0.2 GB, only 126M params) — queued as lesion variant.
- *Q4_K_M > Q4_0*: plausible; our embed/head Q4_0 could A/B against
  IQ4_NL (Unsloth's embed choice). Queued.
- *Second blockwise pass after mixing*: valid — v4 inputs differ from
  v3 training conditions. Queued after final mix is chosen.
- *HumanEval-50 noise*: correct (±~14 pts 95% CI); run full 164 for
  finalists. Queued.

### Router overlap diagnostic (2026-12-11)

Dual-stream pass (BF16 prefix vs v3-quantized prefix, 16 calib blocks):
top-8 router overlap mean **78.7%** (90.5% at L0 → ~71–75% for L23+),
router-logit cosine ≈0.999 throughout (selections flip among near-tied
experts), activation relative error grows 0.13 (L0) → 0.52 (L39).
Router weights themselves are precise F32; drift is input-driven.
A router-KL term with dual-stream targets is a possible pass-3 lever.

### v5 = blockwise pass 2 on final mix (2026-12-11)

Pass-2 states (all 40 layers retrained with ssm_out/attn_output/shared
expert frozen precise in student) exported with the lesion-shared
recipe. Measured vs lesion-shared (same recipe, pass-1 states):

| Metric | lesion-shared (pass1) | v5 (pass2) |
|---|---:|---:|
| WikiText-2 PPL | 9.356 | **9.321** |
| GSM8K-50 raw / normalized | 34 / 36 | 29 / 33 |
| HumanEval-50 | 29/50 | 30/50 |
| tg128 | — | 65 t/s (bench variance) |
| VRAM delta @8k / @32k | — / — | 9556 / 10073 MiB |

Pass 2 is within noise of pass 1 on every metric (n=50 evals ±~3
problems). The mixed-precision allocation, not re-alignment, was the
lever. Remaining candidates: dual-stream blockwise with router KL,
latent-code (STE) blockwise QAT, MTP draft head — see TASKS Phase 6.

### Tiebreak (2026-12-11): v5 vs lesion-shared, larger evals

| Metric | v5 (pass2) | lesion-shared (pass1) |
|---|---:|---:|
| WikiText-2 PPL | **9.32** | 9.36 |
| HumanEval-164 | **92/164 (56.1%)** | 89/164 (54.3%) |
| GSM8K-250 raw (last-number extractor) | 156/250 | 166/250 |
| GSM8K-250 float-normalized | 169/250 | 176/250 |
| GSM8K-250 extractor-v2 (####/boxed/answer-pattern first) | 171/250 | 177/250 |

Statistically tied overall (combined 263 vs 266 of 414 problems);
v5 wins PPL + HumanEval and is the final artifact. GSM rescoring shows
~5% of answers were extraction losses (trailing numbers after a correct
stated answer), not reasoning errors — full completions for GSM-250 are
saved in `results/*gsm8k250.json` for offline rescoring.

### Extraction-fix attribution (2026-12-11, HE-50 v5)

| Protocol | HumanEval-50 |
|---|---:|
| Original (join-all-blocks extraction) | 30/50 |
| + logit-bias-unicode only | 31/50 |
| + extract-first-block only | **47/50** |
| + both | 47/50 |

HE-164 with extract-first+bias: **116/164 (70.7%)** vs 92/164 under the
original extractor. The dominant "code quality" gap was an extractor
bug (joining the solution block with alternative-snippet blocks).
IQ2_XS under the original extractor scored 49/50 (HE-50) and was at
53/54 pace when its HE-164 rerun was cancelled for time — it remains
ahead on code, but by far less than the raw v1–v3 numbers suggested.
Full generations for all HE-164 runs are saved in `results/*.json`.

Wrap-up: winner promoted to canonical names
(`models/monkeypuzzle-35b-a3b-00001-of-00002.gguf` + engram symlink),
BF16 checkpoint and superseded variants/states deleted (disk 713→~560 GB
used). Re-running any stage requires re-downloading BF16
(`Qwen/Qwen4-35B-A3B`, ~40 min) — pipeline commands in TASKS/docs.

## Baseline runtime facts established

- Upstream llama.cpp `qwen4exp` runs this model on the RTX 3060:
  UD-IQ2_XS at `-ngl 30` → pp512 ≈ 876 t/s, tg128 ≈ 29 t/s.
  Full offload (`-ngl 99`) OOMs: CUDA buffer allocation 11606 MiB.
- A fully-VRAM ternary main trunk (~8 GB) would offload all layers and
  should decode considerably faster than the partial-offload IQ2_XS
  numbers above (no CPU-layer bottleneck), but still slower than
  Unsloth's B200 numbers (168 t/s tg at IQ1_S) by hardware ratio.
