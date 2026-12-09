#!/usr/bin/env python3
"""Tiny end-to-end test of the streaming quantizer (CPU).

Builds a small random Qwen4-MoE text model (hidden 512 so all rotated
widths are >= group 128, 5 layers incl. PLE at layer 1), then:
  a) checks streaming layer loads/forwards match the resident model
     (kwargs + PLE wrapper correctness),
  b) checks precomputed PLE embeddings match the resident embedding,
  c) runs streaming GPTQ for layers 0-1 and validates the states.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

from squishml.streaming import DictCheckpoint, StreamQuantizer, TEXT_PREFIX


def tiny_config():
    return Qwen4MoeTextConfig(
        vocab_size=512, hidden_size=512, num_hidden_layers=5,
        num_attention_heads=8, num_key_value_heads=2, head_dim=64,
        linear_key_head_dim=64, linear_value_head_dim=64,
        linear_num_key_heads=4, linear_num_value_heads=8,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=128, shared_expert_intermediate_size=128,
        num_experts=8, num_experts_per_tok=2,
        hc_count=4, hc_lowrank=64,
        ple_layer_ids=[2], ple_embed_dim=512,
        ngram_size=3, heads_per_ngram=2,
        ngram_vocab_size_base=1000, split_ngram_parts=4,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32,
        indexer_budget=64,
        layer_types=["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"],
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0,
                         "partial_rotary_factor": 0.25},
        eos_token_id=2, bos_token_id=1,
    )


def main():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = Qwen4MoeTextModel(cfg).to(torch.bfloat16).eval()
    sd = {TEXT_PREFIX + k: v.detach().clone() for k, v in model.state_dict().items()}
    calib = torch.randint(3, 512, (8, 32))
    q = StreamQuantizer(device="cpu", dtype=torch.bfloat16, log=print,
                        checkpoint=DictCheckpoint(sd), config=cfg)

    # (b) PLE embeddings vs resident module
    emb = q.precompute_ple_embeddings(calib)
    with torch.no_grad():
        ref = model.layers[1].ple.ple_embedding(calib, cache=None)
    md = (ref.float() - emb.float()).abs().max().item()
    print("PLE emb max diff:", md, ref.shape, emb.shape)
    assert md < 1e-3, md

    # (a) streaming layer forward vs resident layer forward (layer 0 and PLE layer 1)
    embed = model.embed_tokens(calib)
    x = embed.repeat(1, 1, q.hc)
    with torch.no_grad():
        for li in (0, 1):
            layer = q.load_layer(li)
            res_layer = model.layers[li]
            kw = q.make_kwargs(calib)
            if li == q.ple_layer:
                q._ple_current.current = emb.to(torch.bfloat16)
            out_stream = q.layer_forward(layer, x, calib)
            out_res = res_layer(x, ple_input_ids=calib, **kw)
            if isinstance(out_res, tuple):
                out_res = out_res[0]
            md = (out_stream.float() - out_res.float()).abs().max().item()
            print(f"layer {li} forward max diff: {md:.3e}")
            assert md < 1e-2, md
            x = out_res
            del layer

    # (c) streaming GPTQ layers 0..1
    with tempfile.TemporaryDirectory() as td:
        try:
            q.quantize(calib, td, batch=4, stop_after=1)
            print("quantize stop_after raised as expected")
        except KeyboardInterrupt as e:
            print("stopped:", e)
        from openbonsai.formats.state import load_state
        for li in (0, 1):
            st = load_state(Path(td) / "layers" / f"{li:04d}.safetensors")
            print(f"layer {li} state: {len(st.tensors)} tensors, block={st.block}")
            for k, t in sorted(st.tensors.items()):
                assert set(t.codes.unique().tolist()) <= {-1, 0, 1}, k
                print(f"  {k}: codes {tuple(t.codes.shape)} scales {tuple(t.scales.shape)}")
    print("TINY STREAMING TEST PASSED")


if __name__ == "__main__":
    main()
