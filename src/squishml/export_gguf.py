#!/usr/bin/env python3
"""Export a SquishML qwen4exp GGUF (precise validation mode or ternary PTQ1_0).

Layout follows the Unsloth UD-IQ2_XS main file (docs/gguf_layout_unsloth_iq2xs_main.txt)
with two simplifications the runtime supports: separate attn_qkv/attn_gate
and ssm_beta/ssm_alpha instead of the converter's merged tensors, and
separate hc_*_down / hc_*_inject instead of hc_*_down_inject. No MTP/nextn
tensors, no vision. The PLE n-gram table is NOT in this file: it ships as a
separate GGUF shard (Unsloth's IQ4_NL engram file) loaded via `--ple`;
only the small PLE projection tensors and ple.* metadata live here.

Modes:
  precise  -- every tensor from BF16 checkpoint (F16/F32), no prism metadata.
              Validates layout/transforms against upstream llama.cpp.
  ternary  -- PTQ1_0 folded tensors from the streaming GPTQ state
              (signs/block from that state), precise tensors as F16/F32.

Row permutations replicate the llama.cpp converter:
  - Gated DeltaNet V heads grouped->tiled (in_proj_qkv V rows, in_proj_z,
    conv1d V channels, in_proj_a/b rows, A_log, dt_bias).
  - ssm_out columns: grouped in ternary mode (+ prism.hadamard.gdn_v_grouped),
    tiled (column-permuted) in precise mode.
Transforms: RMSNorm weights stored as 1+w except linear_attn.norm;
ssm_a = -exp(A_log); conv1d squeezed [C,1,K]->[C,K]; indexer q/k split
from index_qk_proj; expert gate_up split gate/up halves.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from openbonsai.formats.gguf import (
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    GGML_PTQ1_0,
    GGML_Q4_0,
    GGUFReader,
    TensorInfo,
    float_payload,
    f32_forward,
    layout,
    write_gguf,
)
from openbonsai.formats.ptq1_0 import encode as ptq_encode
from openbonsai.formats.state import load_state

from .streaming import Checkpoint, TEXT_PREFIX

FTYPE_MOSTLY_F16 = 1
FTYPE_MOSTLY_PTQ1_0 = 143


def v_head_perm(n_k: int, n_v: int, unit: int) -> np.ndarray:
    """Grouped->tiled V-head row permutation: gguf row t holds HF row perm[t]."""
    if n_v % n_k:
        raise ValueError("n_v must be a multiple of n_k")
    rep = n_v // n_k
    return np.arange(n_v * unit).reshape(n_k, rep, unit).transpose(1, 0, 2).reshape(-1)


@dataclass
class Spec:
    name: str                      # GGUF tensor name
    ne: tuple[int, ...]            # GGUF dims (ne[0] = contiguous/input width)
    kind: str                      # ptq2d | ptq_gate_exps | ptq_up_exps | ptq_down_exps | precise
    hf_name: str | None = None     # full checkpoint tensor name (precise source / precise mode)
    state_key: str | None = None   # ternary state key (relative)
    op: str = "copy"               # f32_forward op for precise F32 tensors
    gtype: int = GGML_F16          # precise-mode ggml type (ignored for ptq kinds in ternary mode)
    perm: np.ndarray | None = None      # HF dim0 row permutation (applied both modes where relevant)
    col_perm_precise: np.ndarray | None = None  # precise-mode only (ssm_out tiling)
    row_slice: tuple[int, int] | None = None    # HF dim0 slice (indexer split)
    part: str | None = None        # experts gate_up part: 'gate' | 'up'


class Layout:
    def __init__(self, tc):
        self.tc = tc
        self.specs: list[Spec] = []
        self._build()

    def _add(self, *a, **kw):
        self.specs.append(Spec(*a, **kw))

    def _build(self):
        tc = self.tc
        hid = tc.hidden_size
        hc = tc.hc_count
        hcd = hc * hid
        lr = tc.hc_lowrank
        vocab = tc.vocab_size
        nk = tc.linear_num_key_heads
        nv = tc.linear_num_value_heads
        dk = tc.linear_key_head_dim
        dv = tc.linear_value_head_dim
        qk_dim = nk * dk
        v_dim = nv * dv
        nh = tc.num_attention_heads
        nkv = tc.num_key_value_heads
        hd = tc.head_dim
        E = tc.num_experts
        inter = tc.moe_intermediate_size
        sinter = tc.shared_expert_intermediate_size
        vperm = v_head_perm(nk, nv, dv)
        hperm = v_head_perm(nk, nv, 1)
        # full-row perms with identity head segments
        qkv_perm = np.concatenate([
            np.arange(2 * qk_dim),
            2 * qk_dim + vperm])
        conv_chan = 2 * qk_dim + v_dim
        conv_perm = np.concatenate([
            np.arange(2 * qk_dim),
            2 * qk_dim + vperm])
        col_vperm = v_head_perm(nk, nv, dv)  # for ssm_out input cols (precise mode)

        def P(name):  # checkpoint prefix for a relative module path in layer i
            return name

        # endpoints + final mixer
        self._add("token_embd.weight", (hid, vocab), "ptq2d",
                  hf_name=TEXT_PREFIX + "embed_tokens.weight",
                  state_key="embed_tokens", gtype=GGML_F16)
        self._add("output.weight", (hid, vocab), "ptq2d",
                  hf_name="lm_head.weight", state_key="lm_head", gtype=GGML_F16)
        self._add("output_hc_norm.weight", (hcd,), "precise",
                  hf_name=TEXT_PREFIX + "hyper_connection_mixer.hc_norm.weight",
                  op="plus1", gtype=GGML_F32)
        self._add("output_hc_down.weight", (hcd, lr), "precise",
                  hf_name=TEXT_PREFIX + "hyper_connection_mixer.input_mix_weight_down.weight",
                  gtype=GGML_F16)
        self._add("output_hc_up.weight", (lr, hcd), "precise",
                  hf_name=TEXT_PREFIX + "hyper_connection_mixer.input_mix_weight_up.weight",
                  gtype=GGML_F16)

        for i in range(tc.num_hidden_layers):
            p = f"{TEXT_PREFIX}layers.{i}."
            blk = f"blk.{i}."
            kind = tc.layer_types[i]
            specs: list[Spec] = []
            def A(*a, **kw):
                specs.append(Spec(*a, **kw))

            # hyper-connections (2 per layer)
            for pre, hf_pre in (("hc_attn_", "attn_hyper_connection."),
                                ("hc_ffn_", "mlp_hyper_connection.")):
                A(f"{blk}{pre}norm.weight", (hcd,), "precise",
                  hf_name=p + hf_pre + "hc_norm.weight", op="plus1", gtype=GGML_F32)
                A(f"{blk}{pre}down.weight", (hcd, lr), "precise",
                  hf_name=p + hf_pre + "input_mix_weight_down.weight", gtype=GGML_F16)
                A(f"{blk}{pre}inject.weight", (hcd, hc), "precise",
                  hf_name=p + hf_pre + "block_inject_weight.weight", gtype=GGML_F16)
                A(f"{blk}{pre}up.weight", (lr, hcd), "precise",
                  hf_name=p + hf_pre + "input_mix_weight_up.weight", gtype=GGML_F16)

            if kind == "linear_attention":
                A(f"{blk}attn_qkv.weight", (hid, 2 * qk_dim + v_dim), "ptq2d",
                  hf_name=p + "linear_attn.in_proj_qkv.weight",
                  state_key=f"layers.{i}.linear_attn.in_proj_qkv", gtype=GGML_F16, perm=qkv_perm)
                A(f"{blk}attn_gate.weight", (hid, v_dim), "ptq2d",
                  hf_name=p + "linear_attn.in_proj_z.weight",
                  state_key=f"layers.{i}.linear_attn.in_proj_z", gtype=GGML_F16, perm=vperm)
                A(f"{blk}ssm_out.weight", (v_dim, hid), "ptq2d",
                  hf_name=p + "linear_attn.out_proj.weight",
                  state_key=f"layers.{i}.linear_attn.out_proj", gtype=GGML_F16,
                  col_perm_precise=col_vperm)
                A(f"{blk}ssm_conv1d.weight", (tc.linear_conv_kernel_dim, conv_chan), "precise",
                  hf_name=p + "linear_attn.conv1d.weight", op="squeeze", gtype=GGML_F32,
                  perm=conv_perm)
                A(f"{blk}ssm_a", (nv,), "precise",
                  hf_name=p + "linear_attn.A_log", op="neg_exp", gtype=GGML_F32, perm=hperm)
                A(f"{blk}ssm_dt.bias", (nv,), "precise",
                  hf_name=p + "linear_attn.dt_bias", op="copy", gtype=GGML_F32, perm=hperm)
                A(f"{blk}ssm_norm.weight", (dv,), "precise",
                  hf_name=p + "linear_attn.norm.weight", op="copy", gtype=GGML_F32)
                A(f"{blk}ssm_beta.weight", (hid, nv), "precise",
                  hf_name=p + "linear_attn.in_proj_b.weight", gtype=GGML_F16, perm=hperm)
                A(f"{blk}ssm_alpha.weight", (hid, nv), "precise",
                  hf_name=p + "linear_attn.in_proj_a.weight", gtype=GGML_F16, perm=hperm)
            else:
                q_out = nh * hd * 2
                kv_out = nkv * hd
                A(f"{blk}attn_q.weight", (hid, q_out), "ptq2d",
                  hf_name=p + "self_attn.q_proj.weight",
                  state_key=f"layers.{i}.self_attn.q_proj", gtype=GGML_F16)
                A(f"{blk}attn_k.weight", (hid, kv_out), "ptq2d",
                  hf_name=p + "self_attn.k_proj.weight",
                  state_key=f"layers.{i}.self_attn.k_proj", gtype=GGML_F16)
                A(f"{blk}attn_v.weight", (hid, kv_out), "ptq2d",
                  hf_name=p + "self_attn.v_proj.weight",
                  state_key=f"layers.{i}.self_attn.v_proj", gtype=GGML_F16)
                A(f"{blk}attn_output.weight", (nh * hd, hid), "ptq2d",
                  hf_name=p + "self_attn.o_proj.weight",
                  state_key=f"layers.{i}.self_attn.o_proj", gtype=GGML_F16)
                A(f"{blk}attn_q_norm.weight", (hd,), "precise",
                  hf_name=p + "self_attn.q_norm.weight", op="plus1", gtype=GGML_F32)
                A(f"{blk}attn_k_norm.weight", (hd,), "precise",
                  hf_name=p + "self_attn.k_norm.weight", op="plus1", gtype=GGML_F32)
                iq = tc.indexer_n_heads * tc.indexer_head_dim
                ik = tc.indexer_kv_heads * tc.indexer_head_dim
                A(f"{blk}indexer.q_proj.weight", (hid, iq), "precise",
                  hf_name=p + "self_attn.indexer.index_qk_proj.weight",
                  gtype=GGML_F16, row_slice=(0, iq))
                A(f"{blk}indexer.k_proj.weight", (hid, ik), "precise",
                  hf_name=p + "self_attn.indexer.index_qk_proj.weight",
                  gtype=GGML_F16, row_slice=(iq, iq + ik))
                A(f"{blk}indexer.q_norm.weight", (tc.indexer_head_dim,), "precise",
                  hf_name=p + "self_attn.indexer.q_layernorm.weight", op="plus1", gtype=GGML_F32)
                A(f"{blk}indexer.k_norm.weight", (tc.indexer_head_dim,), "precise",
                  hf_name=p + "self_attn.indexer.k_layernorm.weight", op="plus1", gtype=GGML_F32)

            # MoE
            A(f"{blk}ffn_gate_inp.weight", (hid, E), "precise",
              hf_name=p + "mlp.gate.weight", op="copy", gtype=GGML_F32)
            A(f"{blk}ffn_gate_inp_shexp.weight", (hid,), "precise",
              hf_name=p + "mlp.shared_expert_gate.weight", op="copy", gtype=GGML_F32)
            A(f"{blk}ffn_gate_exps.weight", (hid, inter, E), "ptq_gate_exps",
              hf_name=p + "mlp.experts.gate_up_proj",
              state_key=f"layers.{i}.mlp.experts.gate_up_proj", gtype=GGML_F16, part="gate")
            A(f"{blk}ffn_up_exps.weight", (hid, inter, E), "ptq_up_exps",
              hf_name=p + "mlp.experts.gate_up_proj",
              state_key=f"layers.{i}.mlp.experts.gate_up_proj", gtype=GGML_F16, part="up")
            A(f"{blk}ffn_down_exps.weight", (inter, hid, E), "ptq_down_exps",
              hf_name=p + "mlp.experts.down_proj",
              state_key=f"layers.{i}.mlp.experts.down_proj", gtype=GGML_F16)
            A(f"{blk}ffn_gate_shexp.weight", (hid, sinter), "ptq2d",
              hf_name=p + "mlp.shared_expert.gate_proj.weight",
              state_key=f"layers.{i}.mlp.shared_expert.gate_proj", gtype=GGML_F16)
            A(f"{blk}ffn_up_shexp.weight", (hid, sinter), "ptq2d",
              hf_name=p + "mlp.shared_expert.up_proj.weight",
              state_key=f"layers.{i}.mlp.shared_expert.up_proj", gtype=GGML_F16)
            A(f"{blk}ffn_down_shexp.weight", (sinter, hid), "ptq2d",
              hf_name=p + "mlp.shared_expert.down_proj.weight",
              state_key=f"layers.{i}.mlp.shared_expert.down_proj", gtype=GGML_F16)

            if (tc.ple_layer_ids or []) and tc.ple_layer_ids[0] - 1 == i:
                A(f"{blk}ple_key.weight", (hid, hcd), "precise",
                  hf_name=p + "ple.key_proj.weight", gtype=GGML_F16)
                A(f"{blk}ple_value.weight", (hid, hid), "precise",
                  hf_name=p + "ple.value_proj.weight", gtype=GGML_F16)
                for nm, hf_nm in (("ple_norm_key", "norm_key"), ("ple_norm_query", "norm_query"),
                                  ("ple_norm_conv", "norm_conv")):
                    A(f"{blk}{nm}.weight", (hcd,), "precise",
                      hf_name=p + f"ple.{hf_nm}.weight", op="plus1", gtype=GGML_F32)
                A(f"{blk}ple_conv1d.weight", (tc.ple_conv_kernel_size, hcd), "precise",
                  hf_name=p + "ple.conv1d.weight", op="squeeze", gtype=GGML_F16)

            specs.sort(key=lambda s: s.name)
            self.specs.extend(specs)

    def infos(self, mode: str, keep: frozenset = frozenset(),
              q4: frozenset = frozenset()) -> list[TensorInfo]:
        out = []
        for s in self.specs:
            if s.name in q4:
                gt = GGML_Q4_0
            else:
                gt = GGML_PTQ1_0 if (mode == "ternary" and s.kind.startswith("ptq")
                                     and s.name not in keep) else s.gtype
            out.append(TensorInfo(s.name, gt, tuple(int(x) for x in s.ne)))
        return out

    def folded_names(self, keep: frozenset = frozenset(),
                     q4: frozenset = frozenset()) -> list[str]:
        names = []
        for s in self.specs:
            if s.kind.startswith("ptq") and s.name not in keep and s.name not in q4:
                if s.name == "token_embd.weight":
                    continue
                names.append(s.name)
        # output.weight first (convention), rest in file order
        if "output.weight" in names:
            names.remove("output.weight")
            names.insert(0, "output.weight")
        return names


class Producer:
    def __init__(self, layout: Layout, ckpt: Checkpoint, mode: str,
                 state_dir: str | Path | None = None, keep: frozenset = frozenset(),
                 q4: frozenset = frozenset()):
        self.layout = layout
        self.ckpt = ckpt
        self.mode = mode
        self.keep = keep
        self.q4 = q4
        self.state_dir = Path(state_dir) if state_dir else None
        self._spec = {s.name: s for s in layout.specs}
        self._cache_layer = -1
        self._cache_tensors: dict = {}
        self._endpoints: dict = {}

    def _layer_tensors(self, li: int) -> dict:
        if li != self._cache_layer:
            st = load_state(self.state_dir / "layers" / f"{li:04d}.safetensors")
            self._cache_tensors = st.tensors
            self._cache_layer = li
        return self._cache_tensors

    def _endpoint_tensors(self) -> dict:
        if not self._endpoints:
            self._endpoints = load_state(
                self.state_dir / "endpoints" / "state.safetensors").tensors
        return self._endpoints

    def _precise_array(self, spec: Spec) -> np.ndarray:
        """HF tensor -> GGUF-order float32 numpy (before dtype cast)."""
        t = self.ckpt.get(spec.hf_name)
        if spec.part is not None:  # fused gate_up_proj [E, 2I, H] -> gate/up half
            half = t.shape[-2] // 2
            t = t[:, :half] if spec.part == "gate" else t[:, half:]
        if spec.row_slice is not None:
            t = t[spec.row_slice[0]:spec.row_slice[1]]
        if spec.op in ("squeeze",):
            t = f32_forward("squeeze", t.float())
        elif spec.op in ("plus1", "neg_exp"):
            t = f32_forward(spec.op, t.float())
        else:
            t = t.float()
        if spec.perm is not None:
            idx = torch.as_tensor(spec.perm, dtype=torch.long)
            t = t.index_select(0, idx)
        if spec.col_perm_precise is not None and (self.mode == "precise" or spec.name in self.keep):
            idx = torch.as_tensor(spec.col_perm_precise, dtype=torch.long)
            t = t.index_select(1, idx)
        return t.reshape(tuple(reversed(spec.ne)))

    def _q4_payload(self, spec: Spec) -> np.ndarray:
        import sys
        gguf_py = Path(__file__).resolve().parents[2] / "third_party/llama.cpp/gguf-py"
        if str(gguf_py) not in sys.path:
            sys.path.insert(0, str(gguf_py))
        import gguf as _gguf
        t = self._precise_array(spec).float().numpy()
        return np.ascontiguousarray(
            _gguf.quantize(t, _gguf.GGMLQuantizationType.Q4_0), dtype=np.uint8)

    def __call__(self, info: TensorInfo):
        spec = self._spec[info.name]
        if spec.name in self.q4:
            yield self._q4_payload(spec)
            return
        if self.mode == "ternary" and spec.kind.startswith("ptq") and spec.name not in self.keep:
            codes, scales = self._ptq_codes_scales(spec)
            yield ptq_encode(codes, scales)
            return
        if spec.kind == "precise" or spec.kind.startswith("ptq"):
            t = self._precise_array(spec)
            yield float_payload(t, info.gtype)
            return
        raise ValueError(spec.kind)

    def _state_tensor(self, key: str):
        if key in ("lm_head", "embed_tokens"):
            return self._endpoint_tensors()[key]
        li = int(key.split(".")[1])
        return self._layer_tensors(li)[key]

    def _ptq_codes_scales(self, spec: Spec):
        t = self._state_tensor(spec.state_key)
        codes, scales = t.codes, t.scales
        if spec.kind == "ptq2d":
            if spec.perm is not None:
                idx = torch.as_tensor(spec.perm, dtype=torch.long)
                codes = codes.index_select(0, idx)
                scales = scales.index_select(0, idx)
            return codes.numpy(), scales.numpy()
        E = spec.ne[2]
        if spec.kind in ("ptq_gate_exps", "ptq_up_exps"):
            two_i = codes.shape[0] // E
            half = two_i // 2
            cv = codes.view(E, two_i, codes.shape[1])
            sv = scales.view(E, two_i, scales.shape[1])
            part = slice(0, half) if spec.part == "gate" else slice(half, two_i)
            return cv[:, part].reshape(E * half, -1).contiguous().numpy(), \
                sv[:, part].reshape(E * half, -1).contiguous().numpy()
        # down exps: codes already [E*H, I]
        return codes.numpy(), scales.numpy()


def build_kvs(reference: Path, tc, layout_: Layout, mode: str, signs: dict | None,
              block: int | None, split_engram: bool = False,
              keep: frozenset = frozenset(), q4: frozenset = frozenset()) -> list[tuple[str, str, object]]:
    with GGUFReader(reference) as r:
        kv = [(k, t, v) for k, t, v in r.kv]
    out = []
    n = tc.num_hidden_layers
    for k, t, v in kv:
        if k.startswith("split.") or k.startswith("quantize.imatrix."):
            continue
        if k == "qwen4exp.nextn_predict_layers":
            continue
        if k == "qwen4exp.block_count":
            out.append((k, t, n)); continue
        if k == "qwen4exp.attention.recurrent_layers":
            out.append((k, t, [x == "linear_attention" for x in tc.layer_types])); continue
        if k == "qwen4exp.attention.compress_ratios":
            ratio = tc.indexer_compress_ratio
            out.append((k, t, [0 if x == "linear_attention" else ratio
                               for x in tc.layer_types])); continue
        if k == "general.file_type":
            out.append((k, t, FTYPE_MOSTLY_PTQ1_0 if mode == "ternary" else FTYPE_MOSTLY_F16)); continue
        if k == "general.quantized_by":
            out.append((k, t, "SquishML")); continue
        if k == "general.size_label":
            out.append((k, t, "35B")); continue
        if k == "general.name":
            out.append((k, t, "MonkeyPuzzle-35B-A3B" + ("-ternary" if mode == "ternary" else "-precise"))); continue
        out.append((k, t, v))
    if mode == "ternary":
        widths = sorted(signs)
        values: list[int] = []
        for w in widths:
            values.extend(int(x) for x in signs[w].tolist())
        out += [
            ("prism.hadamard.version", "u32", 1),
            ("prism.hadamard.block_size", "u32", int(block)),
            ("prism.hadamard.transform", "str", "normalized-sylvester-walsh-hadamard"),
            ("prism.hadamard.axis", "str", "input-last-dimension"),
            ("prism.hadamard.sign_mode", "str", "explicit"),
            ("prism.hadamard.sign_widths", "arr[i32]", widths),
            ("prism.hadamard.sign_values", "arr[i32]", values),
            ("prism.hadamard.weight_names", "arr[str]", layout_.folded_names(keep, q4)),
            ("prism.hadamard.inverse_weight_names", "arr[str]",
             [] if ("token_embd.weight" in keep or "token_embd.weight" in q4) else ["token_embd.weight"]),
        ]
        if not any(n.endswith("ssm_out.weight") for n in keep):
            out.append(("prism.hadamard.gdn_v_grouped", "bool", True))
    if split_engram:
        # main part of a 2-part split; part 2 is the engram-only GGUF
        # (per_layer_token_embd.weight), whose split.no/count are already 1/2.
        out += [
            ("split.no", "u16", 0),
            ("split.tensors.count", "i32", len(layout_.specs) + 1),
            ("split.count", "u16", 2),
        ]
    return out


def verify_file(path: Path, layout_: Layout, producer: Producer, mode: str,
                keep: frozenset = frozenset(), q4: frozenset = frozenset()) -> dict:
    """Re-read the written GGUF and compare every tensor against the
    expected payload (state codes/scales for PTQ, transformed HF tensors
    for precise). Returns a summary dict; raises on first mismatch."""
    checked = 0
    with GGUFReader(path) as r:
        names = {t.name for t in r.tensors}
        want = {s.name for s in layout_.specs}
        if names != want:
            raise ValueError(f"tensor set mismatch: missing={sorted(want - names)[:5]} "
                             f"extra={sorted(names - want)[:5]}")
        for spec in layout_.specs:
            info = r.info(spec.name)
            if spec.name in q4:
                if info.gtype != GGML_Q4_0:
                    raise ValueError(f"{spec.name}: type {info.gtype} != Q4_0")
                exp = producer._q4_payload(spec).reshape(-1)
                got = r.read(spec.name).reshape(-1)
                if not np.array_equal(got, exp):
                    raise ValueError(f"{spec.name}: Q4_0 round-trip mismatch")
            elif mode == "ternary" and spec.kind.startswith("ptq") and spec.name not in keep:
                if info.gtype != GGML_PTQ1_0:
                    raise ValueError(f"{spec.name}: type {info.gtype} != PTQ1_0")
                codes_exp, scales_exp = producer._ptq_codes_scales(spec)
                codes, scales = r.ptq1_0(spec.name)
                if not (np.array_equal(codes, codes_exp) and np.array_equal(scales, scales_exp)):
                    raise ValueError(f"{spec.name}: PTQ round-trip mismatch")
            else:
                t = producer._precise_array(spec)
                got = r.array(spec.name)
                exp = t.float().numpy()
                if got.shape != exp.shape or not np.allclose(got, exp, rtol=0, atol=0):
                    # F16/BF16 payloads round; compare after cast to that dtype
                    cast = exp.astype(np.float16) if info.gtype == GGML_F16 else exp
                    if got.shape != exp.shape or not np.array_equal(got, cast):
                        md = float(np.abs(got - exp).max()) if got.shape == exp.shape else -1
                        raise ValueError(f"{spec.name}: precise mismatch (maxdiff {md})")
            checked += 1
    return {"checked": checked, "tensors": len(layout_.specs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--reference", required=True, help="reference GGUF for KVs (Unsloth main shard)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["precise", "ternary"], required=True)
    ap.add_argument("--state-dir", default=None, help="streaming quantize output dir (ternary mode)")
    ap.add_argument("--verify", action="store_true", help="re-read output and compare all tensors")
    ap.add_argument("--engram-split", action="store_true",
                    help="declare split part 1 of 2 (engram table is part 2)")
    ap.add_argument("--keep-precise", action="append", default=[],
                    help="fnmatch pattern(s) of GGUF tensor names to keep precise "
                         "(F16) instead of PTQ1_0 (sensitivity lesion studies)")
    ap.add_argument("--q4-precise", action="append", default=[],
                    help="fnmatch pattern(s) to write as Q4_0 instead of PTQ1_0")
    args = ap.parse_args()

    from transformers import AutoConfig
    full = AutoConfig.from_pretrained(args.checkpoint)
    tc = full.text_config if hasattr(full, "text_config") and full.text_config else full
    layout_ = Layout(tc)
    import fnmatch as _fnmatch
    keep = frozenset(s.name for s in layout_.specs
                     if any(_fnmatch.fnmatch(s.name, p) for p in args.keep_precise))
    q4 = frozenset(s.name for s in layout_.specs
                   if any(_fnmatch.fnmatch(s.name, p) for p in args.q4_precise))
    if keep:
        print(f"keep-precise: {len(keep)} tensors -> {sorted(keep)[:4]}")
    if q4:
        print(f"q4-precise: {len(q4)} tensors -> {sorted(q4)[:4]}")
    infos = layout_.infos(args.mode, keep, q4)
    layout_offset = layout(infos)

    signs = block = None
    if args.mode == "ternary":
        sd = Path(args.state_dir)
        ep = load_state(sd / "endpoints" / "state.safetensors")
        signs, block = dict(ep.signs), ep.block
        for li in range(tc.num_hidden_layers):
            st = load_state(sd / "layers" / f"{li:04d}.safetensors")
            block = st.block
            for w, s in st.signs.items():
                if w in signs and not torch.equal(signs[w], s):
                    raise ValueError(f"sign mismatch for width {w} at layer {li}")
                signs[w] = s
        print(f"ternary export: block={block}, sign widths={sorted(signs)}")

    kvs = build_kvs(Path(args.reference), tc, layout_, args.mode, signs, block,
                    split_engram=args.engram_split, keep=keep, q4=q4)
    ckpt = Checkpoint(args.checkpoint)
    producer = Producer(layout_, ckpt, args.mode, args.state_dir, keep=keep, q4=q4)
    result = write_gguf(args.out, kvs, infos, producer, log=print)
    print("wrote", args.out, result)
    if args.verify:
        summary = verify_file(Path(args.out), layout_, producer, args.mode, keep=keep, q4=q4)
        print("VERIFY OK:", summary)


if __name__ == "__main__":
    main()
