# Tasks

Legend: `[x]` done, `[~]` in progress, `[ ]` todo. Phase exit criteria are
the gate for moving on.

## Phase 0 — Investigation & plan (this session)

- [x] T0.1 Hardware/toolchain inventory (3060 12 GB, 39 GiB RAM, 414 GB disk)
- [x] T0.2 Verify model exists; exact param counts per category from all
      33 safetensors headers (`scripts/param_counts.py`)
- [x] T0.3 Read Unsloth Qwen4 research (engram precision vs presence; quant table)
- [x] T0.4 Read Prism Bonsai formats + fork Hadamard allowlist; inspect
      upstream/Prism `qwen4exp.cpp` (PLE-absent support; `build_lora_mm` paths)
- [x] T0.5 Read OpenBonsai method/formats/results; clone repos to `third_party/`
- [x] T0.6 VRAM budget model (`scripts/budget.py`, numbers reproduced)
- [x] T0.7 Prototype ternary core in numpy: Hadamard rotation, RTN ternary,
      PTQ1_0 codec; tests incl. byte-parity vs OpenBonsai codec
- [x] T0.8 Feasibility verdict + decision gate (`docs/FEASIBILITY.md`)
- [x] T0.9 Build upstream llama.cpp CUDA locally (build 756aea7, RTX 3060 detected)

**Exit criterion:** user picks an option from the FEASIBILITY gate (A–E).
✅ **Decision (2026-12-09): measure engram first, then PTQ ternary with
engram dropped.** API teacher approved in principle if cheap
(`docs/API_TEACHER.md`: traces ≈ $0.25 at OpenRouter list prices;
top-64 logprob distillation is not purchasable via API at any price;
spend cap $5, re-confirm before any API calls).

## Phase 1 — Baselines & the engram question

- [x] T1.1 Run an existing Unsloth GGUF quant (UD-IQ2_XS) under local
      llama.cpp; record pp/tg speeds (`llama-bench`): pp512 876 t/s,
      tg128 29.3 t/s at `-ngl 30` (full offload OOMs)
- [x] T1.2 **Engram ablation**: same quant, engram on (SSD-lazy) vs off
      (patched qwen4exp ignoring PLE): WikiText-2 PPL 6.69 → **34.71**
      (+1.65 nats/token), generation degenerates to token salad within
      ~40 tokens. **Dropping the engram is catastrophic, not minor**
      (see docs/RESULTS.md). Decides drop-vs-keep-engram: KEEP (or
      train-for-recovery), pending user re-decision at Phase-1 gate.
- [ ] T1.3 Baseline quality table: BF16-proxy numbers from Unsloth's suite
      vs our local harness on the same subsets (sanity: harness matches)
- [ ] T1.4 Sensitivity scan design (which tensors hurt if ternarized:
      layer 0/1, embed, head, indexer, hyper-connections) — fake-quant
      on a *small* runnable proxy (GGUF quant tensor-type overrides
      `--tensor-type` in llama-quantize can approximate this)

**Exit criteria:** engram-drop cost quantified; runtime path (upstream
Q2_0 vs Prism PTQ1_0) chosen with measurements, not preferences.

## Phase 2 — Quantizer: qwen4moe adapter + MoE GPTQ

- [x] T2.1 venv: Python 3.12 (uv) + torch 2.14.1+cu130 (CUDA OK, sm_86)
      + transformers 5.27.0 (5.20.2 lacks qwen4_moe; 5.27 recognizes it)
- [x] T2.2 Layerwise-streaming executor (`src/squishml/streaming.py`):
      one layer resident at a time, activation capture per layer.
      Tiny-model test (`scripts/test_streaming_tiny.py`): streaming
      layer forwards bit-exact vs resident (incl. PLE layer via
      shard-gathered embeddings), GPTQ states produced for layers 0-1
- [~] T2.3 Attention-side GPTQ for Qwen4 blocks (DeltaNet qkv/z/out,
      sparse-attn q/k/v/o) inside the streaming executor (implemented;
      tiny-validated; real-checkpoint run pending BF16 download)
- [ ] T2.4 MoE GPTQ: router-aware per-expert Hessian capture (gate/up
      share one Hessian per expert; ~4.3 GB if all GPU-resident — use
      CPU accumulation or expert chunking, measure); fused gate_up
      split/GPTQ/refuse; down_proj Hessian; rare-expert fallback.
      NOTE: expert down input width 512 ⇒ global Hadamard block = 512
      (see DESIGN.md) — validate block-512 in Prism runtime early (T3.3)
- [ ] T2.5 Endpoints: ternary lm_head (GPTQ), token embedding (GPTQ w/
      layer-0 gain Hessian; PLE-absent reference), precise-tensor list
- [~] T2.6 Calibration data: WikiText-2 train packed (128x2048,
      `scripts/prepare_calib.py`). UltraChat + traces (API or GGUF
      teacher) are a Phase-4.5 upgrade; test-set guards apply there.
- [~] T2.7 Export PTQ1_0 GGUF (`src/squishml/export_gguf.py`): layout
      shape-validated vs Unsloth reference (0 mismatches on shared
      names); precise-mode validation pending BF16 download.
      Round-trip verification still to add.

**Exit criteria:** tiny/random Qwen4Moe-config model runs the full
pipeline on CPU (like OpenBonsai's tiny tests) and exports a GGUF that
the patched runtime loads; per-layer states resumable.

## Phase 3 — Runtime: Prism fork `qwen4exp` Hadamard support

- [ ] T3.1 Audit every matmul in `qwen4exp.cpp` (main+MTP graphs):
      folded / precise / forbidden classification (table in PR)
- [ ] T3.2 Add arch to allowlist + foldable kinds as needed; MTP-absent
      reserved-graph coverage passes
- [ ] T3.3 CPU parity: top-token agreement ≥99% vs PyTorch fake-quant
      on a small exported GGUF (OpenBonsai's method)
- [ ] T3.4 CUDA: verify PTQ1_0 expert kernels hit fused gate_up shapes;
      `llama-bench` pp512/tg128 on RTX 3060; profile if pathological

**Exit criteria:** patched fork loads our GGUF, CPU-parity passes,
CUDA decode speed sane (≥ ~50% of the Q8_0 GGUF speed at tg).

## Phase 4 — Full quantize run + evaluation

- [x] T4.1 Full streaming GPTQ run over all 40 layers (+endpoints) in
      8093s; per-layer states+reports; 642 identity-Hessian expert
      fallbacks (3.1%, zero routed calibration tokens)
- [x] T4.2 Export final GGUF (split with engram shard); verified
      1021/1021 tensors round-trip; 8.44 GB main file (budget predicted
      ~7.9 GB ternary + precise F16 tensors)
- [x] T4.3 VRAM: server delta 8474 MiB @ctx8192, 9080 MiB @ctx32768
      (G2 met, fully resident except engram tensor on CPU)
- [x] T4.4 Quality: WikiText-2 PPL 10.81 (vs IQ2_XS 6.69), GSM8K-50
      thinking-off 9/50 normalized, generation smoke (coherent, loops
      in thinking on code/math). HumanEval not yet run.
- [ ] T4.5 Failure analysis: worst layers/tensors by ablation; decide
      mixed-precision adjustments (Option D knobs) and re-run affected
      layers only — deferred to Phase 5 decision below.

**Exit criteria:** G1–G6 report published in `docs/RESULTS.md`, honestly,
including where it loses to UD-IQ2_XS/Q4 quants. ✅ v1 numbers recorded.

## Phase 6 — Parked options (assessed 2026-12-11, see RESEARCH.md §7)

- [ ] T6.1 Dual-stream blockwise (original-prefix targets + router KL pass-3)
- [ ] T6.2 Embed/head IQ4_NL or Q4_K via llama-quantize sidecar graft
      (gguf-py lacks those quantizers; expected gain small over Q4_0)
- [ ] T6.3 Hyper-connection mixers to Q8_0 in exporter (frees ~0.34 GB)
- [ ] T6.4 Ternary/Q4 MTP draft head for speculative decoding (~190–480 MB,
      throughput only; needs MTP-graph hadamard coverage test in fork)
- [ ] T6.5 Frequency-bucketed engram rows (only if fully-VRAM engram revives;
      needs mixed-row gather support in fork graph)

## Phase 5 — Quality recovery

- [x] T5.0 Traces recalibration rerun (v2): API teacher traces (2,374
      prompts, $0.39), calib 96 WikiText + 160 trace blocks, full GPTQ
      rerun + export + measure. GSM8K-50 9/50 → 20/50 (normalized);
      PPL 10.81 → 11.48. See docs/RESULTS.md.
- [x] T5.1 Blockwise scale distillation per layer (sequential):
      codes frozen, train group scales per layer vs local BF16 teacher
      layer outputs on quantized-prefix inputs. Pass 1 (all 40, from v2)
      → v3; pass 2 on final mix → v5. HE-164 tiebreak vs lesion-shared
      mix: v5 wins PPL+HE, shared wins GSM — v5 selected as final.
      Wrap-up: canonical artifact promoted, BF16 + superseded
      variants/states deleted (~150 GB reclaimed, disk at 562 GB used).
- [ ] T5.2 Re-add MTP head (ternary) + speculative decoding bench
- [ ] T5.3 Context scaling: 128k ctx VRAM/speed; KV quant (Q4 KV) test
- [ ] T5.4 1-bit variant for comparison (same pipeline, 1-bit codes)
- [ ] T5.5 Publish weights + fork diff + writeup (Apache-2.0)
