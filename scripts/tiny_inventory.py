#!/usr/bin/env python3
"""Inventory a tiny random Qwen4-MoE text model (CPU, no downloads).

Prints the module/parameter tree per decoder-layer kind so the
qwen4moe adapter's LayerPlan can be written against reality:
which nn.Linears exist, which weights are fused Parameters
(routed experts), where PLE lives, hyper-connection modules, etc.
Also smoke-tests a forward pass with PLE disabled (ple_layer_ids=[]).
"""
from __future__ import annotations

import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel


def tiny_config(ple_layer_ids):
    return Qwen4MoeTextConfig(
        vocab_size=512,
        hidden_size=256,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=8,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=ple_layer_ids,
        ple_embed_dim=256,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=1000,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=64,
        layer_types=["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"],
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0,
                         "partial_rotary_factor": 0.25},
        eos_token_id=2,
        bos_token_id=1,
    )


def inventory(model, title):
    print(f"\n===== {title} =====")
    print("text model children:", [n for n, _ in model.named_children()])
    for li in (0, 1, 3):
        layer = model.layers[li]
        print(f"\n-- layer {li} ({type(layer).__name__}) --")
        for name, mod in layer.named_modules():
            if name == "":
                continue
            extra = ""
            if isinstance(mod, torch.nn.Linear):
                extra = f"Linear in={mod.in_features} out={mod.out_features} bias={mod.bias is not None}"
            print(f"  {name:55s} {type(mod).__name__:35s} {extra}")
        print("  parameters (direct):")
        for name, p in layer.named_parameters(recurse=False):
            print(f"    {name:45s} {tuple(p.shape)}")


def main():
    torch.manual_seed(0)
    cfg = tiny_config(ple_layer_ids=[])
    model = Qwen4MoeTextModel(cfg)
    model.eval()
    inventory(model, "PLE disabled (ple_layer_ids=[])")
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    print("\nforward (PLE off) OK, last_hidden_state:", tuple(out.last_hidden_state.shape))

    cfg2 = tiny_config(ple_layer_ids=[1])
    model2 = Qwen4MoeTextModel(cfg2)
    model2.eval()
    names = [n for n, _ in model2.named_modules() if "ple" in n.lower()]
    print("\nPLE modules with ple_layer_ids=[1]:", names[:20])
    with torch.no_grad():
        out2 = model2(input_ids=ids, use_cache=False)
    print("forward (PLE on) OK:", tuple(out2.last_hidden_state.shape))


if __name__ == "__main__":
    main()
