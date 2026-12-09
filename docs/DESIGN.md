# Design (proposed, pending Phase-0 gate decision)

## Target artifact (Option A/D from FEASIBILITY.md)

Text-only GGUF, arch `qwen4exp`:

- **Dropped**: PLE n-gram embedding table + PLE module metadata
  (converter omits `per_layer_token_embd.weight` and `ple.*` keys —
  runtime already supports absence), vision tower + mmproj (no
  `--mmproj`), MTP/nextn tensors in v1.
- **Ternary PTQ1_0** (28 B / 128 weights, FP16 scale/group, Hadamard
  block 4096, shared signs per width), folded weights: routed experts
  `ffn_gate_up_exps`/`ffn_down_exps`, shared expert gate/up/down,
  DeltaNet `attn_qkv`/`attn_gate`/`ssm_out`, full-attn
  `attn_q/k/v/output`, indexer qk (stretch), lm_head, token_embd
  (inverse-lookup form).
- **Kept precise** (F16/F32/Q8_0 as format requires): all norms,
  conv1d, A_log/dt_bias, ssm_alpha/beta, router gates (+shared-expert
  gate), hyper-connection mixers (v1; ~0.34B params ≈ 0.34 GB at Q8_0,
  0.68 GB at F16 — budget decides), biases.
- Optional D-wins if budget allows: embed/head in PQ2_0 instead of
  PTQ1_0, or experts in PQ2_0 with embed/head PTQ1_0. Decide from the
  sensitivity scan, not upfront.

Weights estimate: ternary params ≈ 34.3B × 1.75/8 = 7.50 GB
+ precise small tensors ≈ 0.3–0.5 GB + GGUF overhead ≈ **8.0 GB file**.
VRAM at ctx 8192 ≈ weights + 0.16 GB KV + ~0.5–1 GB compute/context.

## Runtime changes (Prism fork)

1. Add `LLM_ARCH_QWEN4EXP` to the `prism.hadamard` arch allowlist in
   `llama-model.cpp` **only after** the audit in T3.1 passes.
2. Audit: enumerate every `ggml_mul_mat`/`build_lora_mm(_id)` call in
   `qwen4exp.cpp` (main + MTP graphs) and classify each tensor:
   folded / precise / forbidden-to-fold. The loader's reserved-graph
   coverage check must pass with MTP tensors absent.
3. CUDA kernels: PTQ1_0/PQ2_0 MoE expert matmuls already exist in the
   fork for `qwen35moe`; verify the `qwen4exp` expert shapes
   (gate_up fused [256, 1024, 2048]) hit the same path. CPU fallback
   first for parity testing, then CUDA bench.
4. Keep our fork diff minimal and documented (for upstreaming later).

Alternative runtime path if the fork audit fails: **Q2_0-g64 packing**
(stock llama.cpp ≥ b11556, same ternary codes re-grouped to 64 +
rescaled). Cost: 10.1 GB weights — fits only at small ctx/-np 1, and
the embed/head must go ternary. This is the fallback, not the plan.

## Quantizer (extend OpenBonsai; do not rewrite from scratch)

New `qwen4moe` adapter + the following adaptations:

1. **Layerwise streaming executor.** BF16 checkpoint (113.6 GB,
   33 shards) cannot be RAM-resident. Process one decoder layer at a
   time: load that layer's tensors from safetensors (mmap shard files),
   run calibration activations through it on GPU (layer ≈ 0.8B expert
   params ≈ 1.6 GB BF16 + activations — fits 12 GB), GPTQ that layer,
   write codes/scales to the run state, free, next layer. Calibration
   activations (per-layer inputs for 256×2048 tokens) live on CPU RAM /
   disk (~2 GB per boundary tensor) and stream chunk-wise.
   This replaces OpenBonsai's "keep whole BF16 model on GPU" assumption.
2. **MoE GPTQ.** For each layer: capture router assignments on
   calibration tokens; per expert e, Hessian H_e = E[x xᵀ] over tokens
   routed to e (smoothed with the shared-expert/dense Hessian for
   rarely-routed experts; damping ↑). Fused `gate_up_proj` is split
   per expert for GPTQ (gate and up share the input Hessian — GPTQ
   groups them as one matmul with stacked rows, then re-fuse).
   `down_proj` Hessian comes from post-SiLU expert intermediates.
   Experts with too few calibration tokens: fall back to RTN-ternary
   with the dense Hessian (flag in run state; count them).
3. **Hyper-connections & indexer**: keep precise in v1 (not GPTQ'd).
   They participate in forward passes during calibration (activations
   must match the deployed graph, precise tensors included).
4. **PLE-absent reference**: if the gate decision is "drop engram",
   the calibration/teacher reference model is *BF16-with-PLE-zeroed*,
   not BF16-with-PLE. Quantizing toward a target we won't deploy is
   wasted work. (Requires T1.2 measurement + a models-code switch.)
5. **Traces**: generate with the best existing GGUF quant that runs
   here (Unsloth UD-Q4_K_XL via mmap+partial offload, engram on CPU),
   not BF16 — trace *prompts* from GSM8K/MATH/MBPP/OpenCodeInstruct
   train splits + UltraChat, per OpenBonsai's reasoning recipe.
   Teacher logits for any distillation stage likewise come from the
   GGUF quant (documented approximation; BF16 teacher is impossible).
6. **Distillation**: v1 = none (GPTQ-only baseline, measured).
   Stretch = blockwise scale distillation per layer (fit scales so
   quantized layer output matches precise layer output on calibration
   inputs, sequentially). End-to-end scale distillation is out of
   scope for this hardware (FEASIBILITY.md).

## Evaluation

Same harness for BF16-proxy / GGUF-quant / ours:
WikiText-2 PPL (llama-perplexity), mean KLD + top-1 agreement vs the
reference on a fixed prompt/token set (llama.cpp logits compare),
GSM8K-100 and HumanEval-50 subsets (thinking off, greedy) following
OpenBonsai's protocol notes, plus `llama-bench` pp/tg on the 3060.
Report engram-ablation (T1.2) separately from quantization loss.

## Two constraints found in OpenBonsai's code (2026-12-09)

1. **Hadamard block will be 512, not 4096.** OpenBonsai derives one
   global block = largest power of two ≤4096 dividing *every* rotated
   input width (gcd-based). Qwen4's expert `down_proj` input width is
   512, so block = 512. Prism's runtime accepts any power-of-two block
   but has only run *real* models at 4096 (tiny random models at 128).
   Mitigations: (a) accept block 512 and validate with CPU-parity +
   quality measurement; (b) keep `down_proj` in an unrotated format
   (Q2_0-g64) and rotate everything else at 4096 — costs ~3.0 GB for
   down-projections alone and loses rotation where SiLU outputs are
   most heavy-tailed. Default plan: (a), revisit if quality/runtime
   tests fail.
2. **Per-expert Hessians are the memory bottleneck.** OpenBonsai's
   `quantize_layer` keeps one fp32 Hessian [in,in] per linear in a
   GPTQ group. Naively grouping all experts: gate+up share one Hessian
   per expert (same input), 256 × (2048² × 4 B) ≈ 4.3 GB on GPU —
   too much alongside activations on 12 GB. Plan: accumulate expert
   Hessians on CPU (offload per batch) or in expert chunks with
   repeated forwards; decide by measurement in T2.4. `down_proj`
   Hessians are small ([512,512]).

## Risks

- MoE GPTQ quality unknown; per-expert Hessians from ~256×2048 tokens
  over 256 experts ≈ 2k tokens/expert/layer average — thin. Mitigation:
  more calibration tokens for expert Hessians (cheap: router capture
  is a forward pass), Hessian smoothing, RTN fallback accounting.
- Prism fork drift: pin to a commit; keep diff tiny; CPU parity test
  (top-token agreement vs PyTorch fake-quant) before trusting CUDA.
- Time: GPTQ on CPU/GPU-streamed 32B expert params. Budget days of
  unattended runs with per-layer checkpoints (OpenBonsai's stage/DONE
  design, which we reuse).
