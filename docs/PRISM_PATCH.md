# Prism fork: qwen4exp Hadamard support (local patch record)

The PrismML llama.cpp fork (`third_party/prism-llama`, branch `prism`)
has PTQ1_0/PQ2_0 kernels and Hadamard folding, but its loader refuses
`prism.hadamard` files for architectures outside an allowlist in
`src/llama-model.cpp` (`load_tensors_hadamard`): llama, qwen3,
qwen3moe, qwen35, qwen35moe, qwen3next, dspark, gemma4, dflash.
`qwen4exp` (the GGUF arch for Qwen4-35B-A3B) is missing.

## Audit summary (why adding it is sound, pending empirical parity)

In `src/models/qwen4exp.cpp` (Prism fork), every matmul that reads a
weight we fold goes through `build_lora_mm` / `build_lora_mm_id` /
`build_ffn` with sign tensors, all of which apply the Hadamard input
transform via `build_hadamard_input`:

| Folded tensor (ours) | Path in qwen4exp graph |
|---|---|
| attn_qkv / attn_gate (separate) | `build_lora_mm(wqkv[_gate], ..., wqkv[_gate]_s)` |
| ssm_out | `build_lora_mm(ssm_out, ..., ssm_out_s)` |
| attn_q/k/v/output | `build_lora_mm(wq/wk/wv/wo, ..., *_s)` |
| ffn_gate/up/down_exps | `build_moe_ffn` -> `build_lora_mm_id(..., *_s, slots)` |
| ffn_gate/up/down_shexp | `build_ffn(..., ffn_*_shexp_s)` |
| output.weight | `build_lora_mm(output, ..., output_s)` |
| token_embd.weight | inverse-lookup registration in loader |

Foldable-name kinds in the loader already include all of the above
(`attn_qkv`, `attn_gate`, `ssm_out`, `ffn_*_exps`, `ffn_*_shexp`,
`output.weight`). Tensors we keep precise (hyper-connections,
indexer, PLE projections, routers, ssm_alpha/beta) also pass through
`build_lora_mm` but without sign tensors, so they are unaffected.

Caveat: the loader's reserved-graph coverage check must pass with no
MTP/nextn tensors in the file (our export omits them). This is
verified empirically in T3.3, not assumed.

## Additional patch: `qwen4` pre-tokenizer preset

The fork's vocab does not know the `qwen4` pre-tokenizer type that
Qwen4 GGUFs carry (`tokenizer.ggml.pre = "qwen4"`), and its CLI has no
`--ple` flag yet. Two consequences for our artifact:

- Engram delivery uses **split GGUF naming** instead of `--ple`:
  `monkeypuzzle-35b-a3b-ternary-00001-of-00002.gguf` (split.no=0,
  split.count=2, split.tensors.count=1022) +
  `...-00002-of-00002.gguf` (the engram-only IQ4_NL shard, split.no=1).
  Standard split loading works in both upstream and the fork.
- Vocab patch (upstream's exact branch, `src/llama-vocab.cpp`):

```cpp
} else if (
        tokenizer_pre == "qwen4") {
    pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
    ignore_merges = true;
    clean_spaces = false;
}
```

The fork already has the `ignore_merges` machinery and the `QWEN35`
pre-tokenizer regex, so this is the whole port.

## The patch (one line + comment)

In `third_party/prism-llama/src/llama-model.cpp`, in the arch switch
inside `load_tensors_hadamard`:

```cpp
case LLM_ARCH_GEMMA4:
case LLM_ARCH_QWEN4EXP: // qwen4exp.cpp routes every matmul through build_lora_mm/build_lora_mm_id
case LLM_ARCH_DFLASH: // dflash.cpp reads fc, attn/ffn conv_proj and the attn/ffn weights only through build_lora_mm
```

## Build (CPU parity build used for T3.3)

```sh
git -C third_party/prism-llama sparse-checkout disable   # if sparse-cloned
cmake -S third_party/prism-llama -B third_party/prism-llama/build-cpu \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
cmake --build third_party/prism-llama/build-cpu -j6 --target llama-cli llama-perplexity llama-bench
```

CUDA build for the real artifact (once parity passes):

```sh
cmake -S third_party/prism-llama -B third_party/prism-llama/build-cuda \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_CURL=OFF
cmake --build third_party/prism-llama/build-cuda -j12 --target llama-cli llama-perplexity llama-bench llama-server
```

## Upstreaming note

This is a local fork patch for the SquishML artifact. If it proves
correct, consider offering it to PrismML/upstream with the parity
test as evidence (their allowlist comment says archs are added when
"verified to apply the activation transform to all folded weights" —
the audit table above plus a top-token parity run is exactly that
evidence). Not submitted as part of this project without user review.
