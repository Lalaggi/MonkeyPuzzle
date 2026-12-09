# OpenBonsai codebase notes for the Qwen4-MoE extension (Phase 2)

From reading `third_party/openbonsai` (commit at clone time, 2026-12-09).
Only the parts that shape our adapter/streaming design.

## Framework shape

- `adapters/base.py` — `ModelAdapter` interface + `LayerPlan`
  (per-layer ordered GPTQ groups of relative Linear names, plus a
  `keep` list). `planned_linears()` enforces: every `nn.Linear` in a
  layer is covered exactly once by `quantized + keep`. This exact-cover
  rule is the main constraint for Qwen4: hyper-connection mixers,
  indexer projections, PLE projections, routers, and every expert
  Linear must be explicitly classified.
- `adapters/qwen3_5.py` — the hybrid-dense reference adapter:
  DeltaNet order `(in_proj_qkv, in_proj_z) → out_proj → gate/up → down`,
  `in_proj_a/b` kept F32. Our Qwen4 DeltaNet layers are analogous;
  full-attention layers add the indexer (keep precise in v1).
- `core/geometry.py` — one global Hadamard block from the gcd of all
  rotated widths (⇒ 512 for Qwen4, see DESIGN.md), one sign vector
  per width.
- `core/gptq.py` — `Hessian` (running XᵀX per Linear, hooks-fed),
  `quantize_linear` (rotate W and H, GPTQ ternary with group-128
  threshold search, no post-refit — refit was measured harmful).
- `stages/quantize.py` — assumes the **whole BF16 model is resident**
  (`capture_layer0_inputs` stores all batches' layer-0 inputs on
  device; per layer, hooks on the group's Linears accumulate Hessians
  over full layer forwards, then weights are replaced in-place with
  dequantized ternary). Per-layer states are checkpointed
  (`quantize/layers/NNNN.safetensors`) and resumable.
- `stages/{calibrate,traces,endpoints,export,evaluate}.py` —
  calibration packing (WikiText-2 train/UltraChat/traces), teacher
  trace generation, head/embedding GPTQ, PTQ1_0 GGUF writing +
  verification, eval harness (NLL/KL/top-1/GSM8K/HumanEval).

## What we must change for Qwen4-35B-A3B on 12 GB / 39 GiB

1. **Streaming executor** (replaces resident-model quantize):
   load one decoder layer at a time from the 33 shards (mmap →
   GPU), capture its input activations from the quantized prefix,
   GPTQ the layer, save state, unload. Layer-0 input capture and
   per-layer kwargs (rotary/masks for DeltaNet vs sparse-attn) follow
   the same hook pattern, but activations stream from CPU/disk.
2. **MoE layer plan**: per layer, groups =
   `(attn/qkv/z or q/k/v [+gate]) → (attn out) → (all experts'
   gate/up + shared gate/up) → (all experts' down + shared down)`,
   `keep = (router gate, shared-expert gate, hyper-connection
   mixers, indexer q/k, PLE.* at layer 1, norms-adjacent smalls)`.
   **Verified in transformers 5.27.0** (`modeling_qwen4_moe.py`):
   routed experts are *fused 3-D Parameters*
   (`Qwen4MoeTextExperts.gate_up_proj` [256,1024,2048],
   `down_proj` [256,2048,512]) applied via `F.linear` in a per-expert
   loop — **not** `nn.Linear`s, so `planned_linears` cannot be reused
   for routed experts. The shared expert *is* an `nn.Linear` MLP.
   Custom capture: instrument `Experts.forward` to accumulate
   per-expert Hessians (gate_up input = block input rows routed to e;
   down input = `silu(gate)·up` for those rows) into CPU accumulators
   (256 × 2048² fp32 ≈ 4.3 GB RAM) while returning the exact original
   output; then GPTQ each expert's fused matrices (gate/up rows share
   one Hessian). Router is precise/deterministic, so routing can be
   recomputed identically during capture.
3. **Hessian memory**: gate/up of one expert share an input Hessian;
   256 experts × 2048² fp32 ≈ 4.3 GB — accumulate on CPU or chunk
   experts (DESIGN.md). Down-proj Hessians are [512,512], cheap.
4. **PLE**: reference model for calibration is BF16-with-PLE-disabled
   (pending T1.2 result); PLE tensors are neither loaded nor exported.
   Layer 1's plan differs from other DeltaNet layers.
5. **GGUF export**: new layout for `qwen4exp` (tensor names/shapes
   from the llama.cpp converter's mapping, in
   `third_party/llama.cpp/convert_hf_to_gguf.py` once downloaded),
   `prism.hadamard.*` metadata, no MTP/nextn tensors, no PLE keys.
   Export verification (round-trip + FP64 function check) reuses
   OpenBonsai's exporter logic with our layout.
6. **Traces/teacher**: GGUF-quant teacher locally, or OpenRouter API
   teacher (docs/API_TEACHER.md; ~$0.25 for a reasoning-mix-sized
   trace set at list prices, pending user key + spend-cap approval).

## Reuse vs rewrite

Reuse as-is (Apache-2.0): `core/gptq.py`, `core/hadamard.py`,
`core/geometry.py`, `core/ternary.py`, `formats/ptq1_0.py`,
`formats/state.py`, `formats/gguf.py`, calibrate/traces/eval logic.
Rewrite/extend: adapter, streaming quantize executor, MoE Hessian
handling, GGUF layout/export for `qwen4exp`, endpoints for untied
head+embedding with PLE-absent gain path.
