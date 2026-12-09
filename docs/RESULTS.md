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

## Baseline runtime facts established

- Upstream llama.cpp `qwen4exp` runs this model on the RTX 3060:
  UD-IQ2_XS at `-ngl 30` → pp512 ≈ 876 t/s, tg128 ≈ 29 t/s.
  Full offload (`-ngl 99`) OOMs: CUDA buffer allocation 11606 MiB.
- A fully-VRAM ternary main trunk (~8 GB) would offload all layers and
  should decode considerably faster than the partial-offload IQ2_XS
  numbers above (no CPU-layer bottleneck), but still slower than
  Unsloth's B200 numbers (168 t/s tg at IQ1_S) by hardware ratio.
