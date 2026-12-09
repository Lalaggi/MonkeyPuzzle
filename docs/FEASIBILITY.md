# Feasibility verdict (Phase 0 gate)

Written 2026-12-09 after: reading the model card + config + safetensors
headers of all 33 shards, Unsloth's Qwen4 quant research page, PrismML's
Bonsai-demo repo and format docs, the full OpenBonsai README/method/format
docs, and inspecting current upstream llama.cpp (`qwen4exp.cpp`) and the
Prism fork (`llama-model.cpp` Hadamard allowlist, `qwen4exp.cpp`).

## Verdict in one paragraph

**The size goal is achievable; the "as close to the original as possible"
goal is only partially achievable on this hardware.** A text-only,
engram-free, ternary PTQ1_0 GGUF of the 35B MoE trunk is ~7.9 GB and fits
12 GB VRAM with room for KV cache — that part is arithmetic, not hope.
But the quality-preserving stages that make Prism's Bonsai good (QAT) and
that make OpenBonsai's PTQ usable (end-to-end scale distillation against a
BF16 teacher) both require running/training the full model, and the BF16
teacher alone is 113.6 GB — it fits neither in 12 GB VRAM nor in 39 GiB RAM.
Layerwise-streaming substitutes exist (GPTQ per layer fits; blockwise
distillation per layer fits), but OpenBonsai's own measurements show
GPTQ-only ternary loses most reasoning/code ability, and blockwise refine
gains were within noise after distillation. Expect a working, coherent,
noticeably degraded model — not a near-BF16 one — unless we invent a
cheaper distillation scheme that works, which is a research project.

## What is NOT too difficult (do these)

1. **Size.** Drop engram (20.48B) + vision (0.45B): 35.90B params remain
   (incl. 0.86B MTP). PTQ1_0 ternary = 7.85 GB; even Q2_0-g64 = 10.1 GB.
   (`scripts/budget.py`)
2. **Runtime.** Upstream llama.cpp already implements this exact
   architecture (`qwen4exp`, incl. Gated DeltaNet, sparse attention with
   indexer, hyper-connections, MTP, and PLE). PLE/engram absence is
   supported by design ("if the key group is absent every field stays
   zero"). The Prism fork has PTQ1_0/PQ2_0 CUDA kernels but its Hadamard
   allowlist excludes `qwen4exp`; adding it requires auditing that every
   folded weight goes through `build_lora_mm`/`build_moe_ffn` — from
   inspection, nearly all do. This is days of careful fork work, with a
   CPU-parity test (like OpenBonsai's) as the safety net.
3. **PTQ quantizer core.** OpenBonsai's algorithm (rotation → sequential
   GPTQ → endpoints → export) is fully documented and Apache-2.0. The
   codec + RTN prototype is already written and tested in this repo
   (`src/squishml/ternary.py`). GPTQ layerwise-streaming from NVMe fits
   this hardware (one 0.8B-param layer on GPU at a time).

## What IS too difficult / infeasible here (don't promise these)

1. **Full self-distillation (OpenBonsai stage 4) at useful scale.**
   Training 270M scale parameters end-to-end needs forward+backward
   through the full 35B model. On 12 GB VRAM / 39 GiB RAM this means
   extreme CPU offload; throughput would be orders of magnitude below
   the 45-min-on-RTX-5090 run OpenBonsai needed for a *9B dense* model.
   Realistic estimate: weeks, with uncertain payoff.
2. **True QAT to recover code/math/agentic quality.** Prism's retained
   quality comes from training we cannot replicate here. OpenBonsai's
   GPTQ-only ablation (their reasoning-mix model pre-distillation:
   GSM8K 10/50 vs 69/100 after distillation, BF16 77/100) is the honest
   expectation for PTQ-only.
3. **MoE GPTQ is not a port, it's new work.** OpenBonsai has no MoE
   adapter. 256 routed experts × 40 layers, each seeing only its routed
   token subset: per-expert Hessians, router-aware calibration capture,
   and fused `gate_up_proj`/`down_proj` 3-D tensors all need new code and
   validation. Doable, but this is the largest single work package.
4. **Engram-drop cost is unknown and could be large.** Unsloth's data
   shows engram *precision* (Q8 vs IQ4) matters little (KLD 0.0352 vs
   0.0375) — it does **not** measure dropping the engram entirely.
   Zeroing a trained-in layer-2 injection could cost far more than
   "a couple of points". This must be measured first (G5) before we
   commit to dropping it; alternatives are 1-bit/ternary engram
   (2.9–4.5 GB) or failing the "fully in VRAM" requirement by streaming
   it from SSD like Unsloth does.

## Decision gate — user, pick a direction

| Option | What we build | Expected quality | Effort/risk |
|---|---|---|---|
| **A. PTQ-only ternary, engram dropped** | Rotation+GPTQ (layerwise streaming) → PTQ1_0 GGUF → Prism-fork `qwen4exp` Hadamard support. Text-only, no MTP in v1. | Coherent general text; code/math/agentic clearly below BF16 (OpenBonsai GPTQ-only is the guide). Engram-drop cost on top. | Medium. The MoE GPTQ + fork audit are the hard parts. |
| **B. A + blockwise distillation** | A, plus per-layer block-reconstruction distillation of scales (layerwise, fits hardware). | Better than A, probably still well below BF16 on code. | Medium-high. |
| **C. Keep engram, 1-bit everywhere** | 1-bit main (~5.0 GB) + ternary engram (4.5 GB) ≈ 9.5 GB, or 1-bit engram (2.9 GB) ≈ 7.9 GB total. | Avoids engram-drop risk; 1-bit main is worse than ternary main (Prism Bonsai-1 retained 89.5% vs 94.6% at 27B scale, with their QAT). | Medium. Engram 1-bit embedding quality unknown. |
| **D. Mixed precision** | Ternary experts (32.2B, the bulk) + higher precision (Q4/Q8) for attention, embed/head, hyper-connections, layer 0–2. PTQ1_0-format constraints may force PQ2_0/Q2_0 packing instead. | Best quality per byte after B; embed/head in BF16 alone was ~half their 9B file, here embed+head ternary-vs-BF16 is 0.22 GB vs 2.0 GB — affordable-ish if we use PQ2_0 headroom. | Medium-high, format complications. |
| **E. Stop / use existing** | Use Unsloth UD-IQ1_S/IQ2 with engram streamed from SSD (violates "fully in VRAM", runs today). | UD-IQ2_XS: 93.8% accuracy vs BF16 95.3% (Unsloth's 300-question suite), KLD 0.16. | Zero. Baseline for measuring everything else. |

## Recommendation

Do **E's measurement first** (build llama.cpp — already in progress —
download one Unsloth quant, measure (i) does `qwen4exp` run well here,
(ii) BF16-quality proxy with vs without engram), then **A** as the main
build with **D**'s cheap wins (keep router/norms/small tensors precise;
consider precise embed/head if budget allows), and treat **B** as a
stretch experiment measured against A. Skip C unless the engram-drop
measurement (G5) comes back catastrophic.

## Addendum 2026-12-09 — Phase-1 measurement changes the answer

User decision at the first gate: measure engram first, then PTQ ternary
with engram dropped. Measurement done (`docs/RESULTS.md`): dropping the
engram costs **+1.65 nats/token** (WikiText-2 PPL 6.69 → 34.71 on
UD-IQ2_XS) and generation degenerates quickly. PTQ toward a PLE-off
reference would preserve that degraded function — it cannot recover
PLE-on quality, because GPTQ only rounds weights; it does not retrain
the network for the missing layer-1 injection.

Revised options:

| Option | Size (weights) | Expected quality | Risks |
|---|---:|---|---|
| **C2. 1-bit main + ternary engram** | 5.05 + 4.48 ≈ 9.5 GB (+precise/KV/overhead ≈ 10.9 GB total) | Engram present; 1-bit main PTQ-only is the weak link (code/math). Engram ternary (embedding) cost unmeasured. | Runtime: PTQ1_0 `per_layer_token_embd` gather on GPU may need new kernel work in Prism fork. |
| **C3. Ternary main + 1-bit engram** | 7.85 + 2.88 ≈ 10.7 GB (+overhead ≈ 11.9 GB) | Best main quality of the keep-engram options; 1-bit engram (embedding) cost unmeasured, plausibly moderate. | Borderline VRAM at ctx ≥8k; same gather-kernel question; custom 1-bit engram packing. |
| **F. Ternary main (fully VRAM) + engram streamed from SSD** | 7.9 GB VRAM + 11.5 GB SSD (IQ4_NL) or 4.5 GB (ternary, if kernel works) | Highest quality path that is buildable: main-side PTQ loss only, engram intact. | Violates "fully in VRAM" for the engram tensor only. This is exactly Unsloth's deployment model. |
| **G. Drop engram + train for recovery** | 7.9 GB | Unknown. Blockwise scale distillation toward PLE-on teacher *might* recover a fraction; starting PPL ~35 leaves a long way back. | Research risk; weeks of experiments; may still land far below BF16. API traces cheap (~$0.25) but training capacity is the bottleneck, not data. |
| **E. Stop; use UD-IQ2_XS as-is** | 12.95 GB main (partial offload) + engram SSD | Already running: 876 pp / 29 tg t/s, PPL 6.69. | Not fully VRAM; IQ2 quality < BF16. |

Recommendation after measurement: **F** if "fully in VRAM" can flex for
the engram table specifically (it is a lookup table read sparsely —
arguably the least "weight-like" tensor in the model), else **C3** with
ctx capped at 4096 and `-np 1`, accepting borderline VRAM. G is a
research bet, not an engineering plan. A (drop engram, PTQ-only) is
withdrawn.

## What was already begun before this gate

- This repo's docs, budget calculator, parameter counter, and a tested
  numpy prototype of the rotation + ternary RTN + PTQ1_0 codec
  (`src/squishml/ternary.py`, cross-checked byte-for-byte against
  OpenBonsai's codec during development).
- Research clones in `third_party/` (OpenBonsai, Prism fork, upstream).
- A background build of upstream llama.cpp with CUDA (for baseline
  measurements).
