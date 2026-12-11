# Research findings (verified 2026-12-09)

Sources are primary where possible. Search snippets were treated as leads
only; every load-bearing claim below was read at the source.

## 1. The model: Qwen/Qwen4-35B-A3B

- HF: https://huggingface.co/Qwen/Qwen4-35B-A3B (Apache-2.0, released 2026-12-04,
  `Qwen4MoeForConditionalGeneration`, 33 BF16 safetensors shards, 113.65 GB).
- Architecture (model card + `config.json`): hybrid
  `10 × (3 × (Gated DeltaNet → MoE) → 1 × (Sparse Attention → MoE))`, 40 layers,
  hidden 2048. MoE: 256 routed experts + 1 shared, 8 routed active/token,
  expert intermediate 512. Full-attention layers: 16 Q heads, 2 KV heads,
  head_dim 256, partial RoPE (factor 0.25), plus an MQA indexer
  (4 Q heads, 1 KV head, head_dim 128, budget 2048 tokens).
  Gated/hyper-connection residual: 4 branches, bottleneck rank 256,
  at every block. Vocab 248,320 (untied embed/head). Native context 1,048,576.
- Exact parameter counts, summed from all 33 safetensors headers
  (`scripts/param_counts.py` reproduces this):

  | Category | Params | Notes |
  |---|---:|---|
  | MoE routed experts (fused `gate_up_proj` [256,1024,2048], `down_proj` [256,2048,512]) | 32.21B | 80 tensors (40 layers × 2) |
  | PLE n-gram embedding ("engram") | 20.48B | 128 shards at layer 1, injected via key/value/conv PLE module |
  | Gated DeltaNet attention | 1.01B | qkv/z/out + gates/conv |
  | MTP head | 0.86B | 1 full-attn MoE layer + fc layers |
  | lm_head | 0.51B | [248320, 2048] |
  | token embedding | 0.51B | [248320, 2048] |
  | vision tower | 0.45B | 27 blocks, hidden 1152 |
  | hyper-connection residual | 0.34B | mixers per block |
  | sparse full attention (+indexer) | 0.29B | 10 layers |
  | shared experts + routers + norms + PLE small | 0.15B | |
  | **Total** | **56.82B** | headline "35B" = everything except engram/MTP/vision |

- Consequence: "35B ternary" done naively on the whole checkpoint is
  56.8B × 1.75/8 = 12.4 GB — does **not** fit. The engram decision is not
  optional; it is the whole ballgame.

## 2. The engram (PLE n-gram embedding)

- What it is: at layer 1 only, token n-grams (size 3, 8 heads per n-gram
  position) are hashed to look up learned embeddings (20.48B values),
  convolved (kernel 4), projected (key 2048→8192, value 2048→2048) and
  added into the hidden stream. Qwen's card: it "improves model quality
  without extra compute or accelerator memory overhead" — because in
  llama.cpp it is lazily read from SSD (`TENSOR_READ_LAZY`,
  `-ot per_layer_token_embd=CPU`, `--load-mode mmap --lazy-mode on`).
- Unsloth research (https://unsloth.ai/docs/models/qwen4, read in full):
  - Engram precision barely matters between Q8_0 (21.76 GB file) and
    IQ4_NL (11.52 GB): mean KLD vs BF16 0.0352 vs 0.0375 on their
    11-set suite; "Dropping UD-Q8_K_XL to IQ4_NL raised mean KLD by 33%"
    refers to dropping the *main quant* from Q8 to ~IQ4, with the
    engram-precision comparison being the 0.0352→0.0375 numbers.
  - **No ablation of removing the engram entirely is published there.**
    The user's recollection ("only adds a couple points") is not supported
    by that page; it conflates engram *precision* with engram *presence*.
    We must measure presence-vs-absence ourselves (task T1.2). Until then,
    treat engram-drop cost as unknown, plausibly several points, possibly
    worse because later layers were trained with the injection present.
  - Unsloth quants for reference (their 300-question thinking suite,
    BF16 = 95.3%): UD-IQ1_S 89.6% (KLD 0.30), UD-IQ2_XS 93.8% (KLD 0.16),
    UD-Q3_K_XL 94.0% (KLD 0.057), UD-Q4_K_XL 95.0% (KLD 0.0375).
    Their hardware table: 1-bit needs 10–11 GB RAM+VRAM, 2-bit 12–16 GB —
    *with the engram on SSD*.

## 3. PrismML Bonsai (what the format/technique actually is)

Sources: https://github.com/PrismML-Eng/Bonsai-demo (README, MODEL-FORMATS.md),
https://github.com/PrismML-Eng/llama.cpp (`prism` branch).

- Bonsai 2 / 2.5 (Qwen3.5/Qwen3.6 bases): ternary weights {-1,0,+1},
  one FP16 scale per group of 128 input weights, blockwise-paired
  Hadamard rotation folded into the stored weights. Three packings of
  the *same* weights:
  - `PTQ1_0` (type 143): 28 bytes/128 weights = **1.75 bpw** (1.625 codes
    via base-3 byte packing + 0.125 scale). Smallest; Prism fork only.
  - `PQ2_0` (type 142): 2.13 bpw, group 128. Prism fork only, faster prefill.
  - `Q2_0` (type 42): upstream group-64 format, 2.25 bpw. Runs in stock
    llama.cpp ≥ b11556 (which merged the Hadamard/sign integration).
- Quality is from Prism's closed QAT pipeline ("no new pretrain" claims
  notwithstanding, retained quality is 94.6% ternary / 89.5% 1-bit of FP16
  at 27B per their July 2026 release). The pipeline is not published;
  only weights + runtime are.
- Runtime Hadamard support is gated by an arch allowlist in
  `llama-model.cpp`: llama, qwen3, qwen3moe, qwen35, qwen35moe, qwen3next,
  dspark, gemma4, dflash. **`qwen4exp` is not on it** (checked on the
  current `prism` branch HEAD). Unsigned-forbidden: folded tensors must be
  on the verified `build_lora_mm` path.

## 4. OpenBonsai (the open PTQ pipeline we would extend)

Sources: https://github.com/esokullu/openbonsai (README = results,
`docs/method.md`, `docs/formats.md`; cloned to `third_party/openbonsai`).

Pipeline (measured end-to-end on Qwen3.5-9B dense and Qwen3-8B dense,
one RTX 5090 32 GB, ~4–5 h each):

1. **Traces (AYOT)**: BF16 teacher answers prompts in its own chat template.
2. **Rotation**: store `W·S·H`; S = one ±1 sign vector per input width
   (shared), H = normalized Sylvester Hadamard in blocks of 4096.
   Runtime computes `H(s⊙x)`. Rotation alone barely helps RTN (10.2→9.1 NLL).
3. **Sequential GPTQ** to ternary codes, group 128, FP16 scale/row-group,
   layer-by-layer in data-flow order, Hessians from already-quantized
   prefix on calibration data (WikiText-2 train + UltraChat + traces).
   This is the big step: dev NLL 8.94 → 3.32.
4. **Endpoints**: ternary LM head (GPTQ on final hidden states) and
   token embedding (GPTQ with H = diag(norm-gain²)). All-ternary: 3.48.
5. **Scale distillation**: codes frozen, train only per-group scale
   multipliers end-to-end vs BF16 top-64 log-probs (+rest bucket),
   4.2M tokens, 1 epoch. 3.48 → 2.89 dev NLL, ARC-Easy 13/20 → 19/20.
6. **Export PTQ1_0 GGUF** with `prism.hadamard.*` metadata; verified
   round-trip + FP64 function check vs PyTorch reference.

Honest limitations from their own tables (Qwen3.5-9B, thinking off):
BF16 GSM8K 77/100, HumanEval 44/50. Official Ternary Bonsai 2 9B:
77/100, 45/50. OpenBonsai generic-data: 30/100, 6/50. OpenBonsai
self-generated-trace calibration: 69/100, 19/50 (pre-distillation
state of that model: GSM8K 10/50 per their refine ablation).
Their current HF model (more-code traces): HumanEval 34/50, with
documented selection/leakage caveats. ScaleQ/CAT-Q-alone and
post-GPTQ scale refit both **failed** in their experiments and are
not in the pipeline. Optional `refine` (blockwise STE training of
codes+scales) helped pre-distillation but was within noise after.

Hardware they used: 32 GB GPU; measured peak ~17.8 GiB for refine,
~16.4 GB for scale distillation on a 9B. "Smaller cards are untested."

Adapters present: `qwen35` (hybrid DeltaNet+full-attn, dense MLP) and
generic `dense` (llama/qwen3/qwen2...). **No MoE adapter. No Qwen4.**
Prism-runtime export only possible for the allowlisted archs above;
others export a latent folder. This is the core extension work for us:
a `qwen4moe` adapter (MoE experts, hyper-connections, indexer,
sparse attention, PLE-absent handling, MTP handling) does not exist.

## 5. llama.cpp runtime state (upstream + Prism fork, inspected directly)

- Upstream **does** implement this model: `src/models/qwen4exp.cpp`
  (GGUF arch `qwen4exp`, tokenizer preset `qwen4`). Both clones in
  `third_party/` were grep-inspected.
- PLE absence is supported: without the `ple.*` metadata group all PLE
  hparams stay zero and the graph skips PLE. Dropping the engram is
  therefore a *converter* choice (omit tensor + metadata), not a graph
  rewrite. (Unsloth's `--ple` flag swaps engram files.)
- In `qwen4exp.cpp` (Prism fork), essentially every matmul goes through
  `build_lora_mm` (which applies Hadamard folding for registered
  weights): DeltaNet qkv/z/out, full-attn q/k/v/o, indexer q/k,
  hyper-connection mixers, PLE key/value, MTP eh_proj, output head,
  and `build_moe_ffn` for experts. Exceptions/notes:
  - Router gate (`ffn_gate_inp`) and shared-expert gate go through
    `build_lora_mm`/`build_moe_ffn` internals but must stay
    high-precision anyway (tiny; sensitive).
  - Foldable tensor *names* in the Prism loader are a fixed kind list
    (`attn_*`, `ffn_*`, `ssm_out`, `output.weight`, ...). Hyper-connection
    and indexer/ple tensors are not in it → keep those tensors
    unfolded (Q8/F16) in v1, or extend the list after audit.
  - MTP graph is separate (`graph_mtp`); Prism's loader verifies folded
    weights on "a reserved graph". Simplest v1: omit MTP tensors
    entirely (speculative decoding off), re-add later.
- KV cache size (fp16): only the 10 full-attention layers have KV;
  2 KV heads × 256 dim × 2 (K+V) × 2 B × 10 layers ≈ 20 KB/token
  → 8192 ctx ≈ 0.16 GB, 32768 ≈ 0.67 GB. DeltaNet state is constant.
  Indexer cache adds a smaller term (budget-capped). Long context is
  cheap on this architecture — the 12 GB problem is weights, not KV.

## 7. LookAtMyQuant (Shin Megami Boson) — assessed 2026-12-11

Sources: https://lookatmyquant.com/compiler/ (read in full),
https://github.com/ShinMegamiBoson/lookatmyquant. Their Qwen4-35B-A3B
builds at 11 GB / 14 GB (user report) score very well; those budgets are
above our 12 GB *total* VRAM envelope once KV/overhead count, so the
interesting question is which *ideas* transfer to our ~9.4 GB build.

Their compiler: measures per-piece KL (every matrix, frequency buckets
of embedding/per-layer tables, KV cache), predicts unmeasured codes from
one noise probe per matrix, then DP-allocates codes under a device cost
model. Headline results are on Gemma 4 E2B / Qwen3.5-4B / SmolLM2 — most
of the gain comes from *reallocating bytes away from lookup tables*
(Gemma's per-layer table at Q6_K 6.56 bpw → IQ4_XS 4.25 bpw, bytes moved
to matrices). Per-matrix width allocation alone: **3–5% KL** (their
Table 5). Their trellis/Lloyd–Max codes run only in their MLX runtime,
not llama.cpp. All results are PTQ (no fine-tuning), with the "cross
term": each matrix fitted to the original model's output given
already-quantized inputs.

Point-by-point vs MonkeyPuzzle:

1. **Sensitivity-guided widths**: we already do this via lesion study
   (embed/head Q4, ssm_out/attn_output/shared F16). Remaining headroom
   spend (~1.9 GB at 32k ctx) candidates are small. Routers are already
   F32 precise — the advice's router concern is input drift (measured:
   78.7% top-8 overlap), not router weight precision.
2. **Frequency-bucketed table rows**: their biggest lever, but it targets
   tables stored at 16-bit/Q6_K in stock recipes. Our embed/head are
   already Q4_0 (4.5 bpw) and the engram is IQ4_NL on SSD (Option F).
   Per-row mixed precision inside one GGUF tensor is not representable
   in stock llama.cpp (one type per tensor; their bucketed plans use
   custom MLX runtime). For the engram it would matter only under a
   fully-VRAM-engram goal (deferred). **Parked.**
3. **Cross-term fitting**: sequential GPTQ already fits each layer given
   quantized-prefix inputs. The valuable extension is *original-prefix*
   targets in blockwise training (dual-stream: teacher outputs on
   teacher inputs as targets), which OpenBonsai's refine pilot also
   found slightly better. **Queued as pass-3 design.**
4. **3-bit MTP drafter (373 MB, 1.34× decode)**: format is theirs
   (trellis, MLX). A ternary PTQ1_0 Qwen4-native MTP would be ~190 MB
   and fits our headroom, but needs MTP GPTQ capture + Prism-fork
   hadamard coverage for the MTP graph. Throughput-only benefit,
   acceptance unknown at ternary. **Parked to Phase 6.**

Also noted from their paper: "fine-tuning helps most where bits are
fewest" — validates our blockwise direction; and exact rewrites
(diagonal rescaling, sign-seed search) did **not** help on their tests,
consistent with our shared-sign Hadamard layout being fine.

## 6. Corrections to the original brief

1. "Engram only adds a couple points (Unsloth)" — **unsupported** (see §2).
   Precision-insensitivity ≠ presence-insensitivity. Measure first.
2. "Ternary per weight, grouped, each group 16-bit, rotation" — correct
   in substance: codes {-1,0,+1}; **scale** per 128 weights is FP16;
   rotation is blockwise Hadamard (4096) with a shared ±1 sign vector
   per input width, folded as W·S·H (not a learned orthogonal matrix).
3. "Self-distillation QAT" — for us the realistic version is OpenBonsai's
   scale-only distillation (codes frozen), not full QAT. Even that does
   not fit this hardware end-to-end (see FEASIBILITY.md). Blockwise
   distillation is the feasible local substitute.
4. Bonsai also exists at MLX 2-bit; irrelevant here (CUDA target).
