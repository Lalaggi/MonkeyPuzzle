# Goals

## Primary goal

A text-only Qwen4-35B-A3B artifact that:

1. **Fits fully in VRAM**: all weights resident on the RTX 3060 (12288 MiB),
   no CPU/SSD offload of any tensor except optionally the vision projector
   (dropped entirely in our design) — measured with `nvidia-smi` during
   generation at a stated context length, not just file size.
2. **Runs in a maintained runtime**: llama.cpp (upstream or the PrismML fork),
   via GGUF, with our changes upstreamable/forkable and documented.
3. **Is as close to BF16 as we can get on this hardware**, measured against
   the BF16 model (not against vibes): mean KLD vs BF16, top-1 agreement,
   WikiText-2 perplexity, and small reasoning suites (GSM8K subset,
   HumanEval subset) in the same harness for both models.

## Non-goals (explicit)

- Vision input (the vision tower is dropped; text-only v1).
- MTP speculative decoding in v1 (can be re-added; it costs 0.86B params).
- 1M-token context. We target 8k–32k context on 12 GB. The architecture's
  KV footprint is small (only 10 of 40 layers have full attention), but
  "fully in VRAM at 1M tokens" is not a goal.
- Matching PrismML's official Bonsai quality. Prism does closed-pipeline
  QAT at datacenter scale; we cannot replicate that on one 3060 (see
  `docs/FEASIBILITY.md`). We aim to get as close as PTQ + limited
  distillation allows, and to *measure* the gap honestly.
- Training a model from scratch, or full QAT of all 35B weights.

## Success criteria (measurable)

| # | Criterion | How measured |
|---|---|---|
| G1 | Artifact ≤ ~8.5 GB weights on disk (PTQ1_0 text-only) | file size |
| G2 | Peak VRAM during generation at ctx 8192 ≤ 11.5 GB | `nvidia-smi` / llama.cpp bench |
| G3 | Generates coherent text (no loop-collapse on standard prompts) | smoke prompts, thinking on/off |
| G4 | Quality reported vs BF16: KLD, top-1, PPL delta | eval harness (Phase 4) |
| G5 | Engram-drop cost measured separately from quantization cost | BF16-with-PLE vs BF16-without-PLE ablation via existing GGUF quant |
| G6 | Reproducible quantize pipeline script, resumable per layer | pipeline run restarted mid-way |

## Constraints

- Single RTX 3060 12 GB, 39 GiB RAM, ~414 GB free disk. This is *the*
  constraint that shapes everything: the BF16 teacher (113.6 GB) does not
  fit in RAM, let alone VRAM. All heavy stages must be layerwise-streaming
  from NVMe or use an existing GGUF quant as a stand-in teacher.
- License: base model Apache-2.0; OpenBonsai Apache-2.0; Prism Bonsai
  weights Apache-2.0. Our output should keep Apache-2.0.
