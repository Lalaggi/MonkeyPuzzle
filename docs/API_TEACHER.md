# API teacher (OpenRouter) — cost & capability check (2026-12-09)

User constraint: happy to use an API teacher if cheap; hard preference to
stay ≤ ~$5 total for the project. Checked against the live OpenRouter
model listing for `qwen/qwen4-35b-a3b`.

## Pricing (queried 2026-12-09)

| | $ / 1M tokens |
|---|---:|
| prompt | 0.024 |
| completion | 0.144 |
| input cache read | 0.0012 |

Context 1,048,576. Supported params include `logprobs` and `top_logprobs`.

## What that buys

| Use | Tokens (OpenBonsai-scale recipe) | Cost estimate |
|---|---|---:|
| AYOT traces: teacher answers to ~1,500 math/code/chat prompts (1.5M generated, ~0.5M prompt with caching) | 1.5M out + 0.5M in | ≈ $0.23 |
| Larger trace set, 5M generated | 5M out + 1.5M in | ≈ $0.76 |
| Full scale-distillation teacher pass (4.2M tokens, teacher-forced) | **not purchasable this way** (below) | — |

So **trace generation via API is comfortably inside the $5 cap** — roughly
the cost of a coffee — and higher quality/faster than generating traces
with a local GGUF quant on a 3060. Recommended when Phase 2 starts
(OpenBonsai showed trace calibration data is the difference between
GSM8K 30/100 and 69/100 for PTQ ternary).

## What it cannot buy

OpenBonsai's stage-4 distillation needs the teacher's **top-64 log-probs
for every position of arbitrary calibration text** (teacher forcing),
plus the residual probability mass. The OpenRouter chat API returns
logprobs only for *generated* completion tokens, and `top_logprobs` is
capped at 20 by the underlying providers/API spec. There is no
`prompt_logprobs` equivalent. Consequences:

1. Exact OpenBonsai-style KL scale distillation against an API teacher
   is **not possible** through OpenRouter, at any price.
2. What *is* possible: sequence-level distillation on teacher
   generations (hard-token CE / SFT on traces) — which is precisely the
   trace-calibration mechanism above — and logprob distillation on
   teacher-generated text (top-≤20 approx, on-policy text only if we
   feed the teacher its own generations back, which drifts off-policy).
3. The binding constraint for stage-4-style training remains local:
   student forward+backward through a 35B model on 12 GB VRAM. The API
   does not fix that; blockwise (per-layer) distillation remains the
   feasible local substitute, with API traces as its training data.

## Caveats

- Served precision/provider is not disclosed by OpenRouter (could be
  FP8/BF16 depending on route). Fine for traces; would matter for exact
  KL work, which we're not doing via API anyway.
- No API key has been used or requested yet. Phase 2 will ask the user
  to provide a key (env var or local config, never committed) and to
  approve a hard spend cap (suggested: $3) before any generation calls.
- Local alternative if API is declined: generate traces with the
  UD-Q4_K_XL GGUF on the 3060 (free, slow — hours for ~1M tokens), or
  reuse public trace datasets. Quality ordering: API BF16-ish teacher >
  Q4 GGUF teacher > IQ2 GGUF teacher.
