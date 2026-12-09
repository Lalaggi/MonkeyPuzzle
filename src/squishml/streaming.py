"""Layerwise-streaming GPTQ ternary quantizer for Qwen4-MoE.

The BF16 checkpoint (113.6 GB) cannot be resident in RAM (39 GiB) or
VRAM (12 GB), so this executor materializes one decoder layer at a
time on the GPU (a real layer is ~0.8B expert params ~1.6 GB BF16),
captures calibration activations through the already-quantized
prefix, GPTQ-rounds that layer's groups in data-flow order, saves the
ternary state for the layer, and unloads it. Activation tensors
between layers live in one preallocated CPU tensor
([blocks, 2048, hc*hidden] BF16, ~4.3 GB for 128 blocks) and expert
Hessians in two preallocated CPU tensors reused every layer — no
per-layer accumulation of codes or activations in RAM (an earlier
version retained every layer's codes in a dict and swap-thrashed).

Reference function = BF16 checkpoint *with* PLE enabled (Option F:
engram kept, streamed from SSD at inference). The PLE table itself is
never materialized: n-gram embeddings for calibration tokens are
precomputed shard-by-shard (squishml.ple) and the live PLE layer math
(norms/gates/conv) runs with real weights at layer 1.

Routed experts in transformers are fused 3D Parameters
(`mlp.experts.gate_up_proj` [E, 2*I, H], `down_proj` [E, H, I]), not
nn.Linears, so expert Hessian capture is custom: an instrumented
Experts.forward accumulates per-expert input second moments into the
preallocated tensors while returning the exact original output.
"""
from __future__ import annotations

import contextlib
import ctypes
import gc
import json
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig

from openbonsai.core.geometry import derive_geometry, make_signs
from openbonsai.core.gptq import Hessian, quantize_linear, quantize_rows
from openbonsai.formats.state import TernaryState, TernaryTensor, save_state

from .ple import gather_embeddings, ngram_row_ids

TEXT_PREFIX = "model.language_model."

KEEP_PATTERNS = (
    "linear_attn.in_proj_a", "linear_attn.in_proj_b",
    "self_attn.indexer.", "mlp.gate", "mlp.shared_expert_gate",
    "attn_hyper_connection.", "mlp_hyper_connection.", "ple.",
)

_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)


def _trim():
    gc.collect()
    _LIBC.malloc_trim(0)


@contextlib.contextmanager
def _default_dtype(dtype):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def is_keep(rel_name: str) -> bool:
    return any(rel_name.startswith(p) for p in KEEP_PATTERNS)


class Checkpoint:
    """Random-access BF16 checkpoint tensors via the safetensors index."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        index = json.loads((self.root / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = index["weight_map"]
        self._handles: dict[str, object] = {}

    def _handle(self, fname: str):
        if fname not in self._handles:
            self._handles[fname] = safe_open(str(self.root / fname), framework="pt")
        return self._handles[fname]

    def get(self, name: str) -> torch.Tensor:
        fname = self.weight_map[name]
        return self._handle(fname).get_tensor(name)

    def get_slice(self, name: str, rows: slice) -> torch.Tensor:
        fname = self.weight_map[name]
        return self._handle(fname).get_slice(name)[rows]

    def names(self, prefix: str) -> list[str]:
        return [n for n in self.weight_map if n.startswith(prefix)]


class DictCheckpoint:
    """In-memory checkpoint with the Checkpoint interface (tiny tests)."""

    def __init__(self, state_dict: dict[str, torch.Tensor]):
        self.sd = state_dict
        self.weight_map = {k: "mem" for k in state_dict}

    def get(self, name: str) -> torch.Tensor:
        return self.sd[name]

    def names(self, prefix: str) -> list[str]:
        return [n for n in self.sd if n.startswith(prefix)]


class _CurrentEmb(torch.nn.Module):
    """Stand-in for the n-gram Embedding table during layer-1 capture."""

    def __init__(self, device):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(0, device=device), requires_grad=False)
        self.current: torch.Tensor | None = None

    def forward(self, ids):
        emb = self.current
        if emb is None:
            raise RuntimeError("PLE current embeddings not set for this batch")
        return emb.view(*ids.shape, emb.shape[-1] // ids.shape[-1]).to(device=ids.device)


class StreamQuantizer:
    def __init__(self, ckpt_dir: str | Path | None = None, device: str = "cuda",
                 dtype=torch.bfloat16, log=print, *, checkpoint=None, config=None):
        self.device = torch.device(device)
        self.dtype = dtype
        self.log = log
        self.ckpt = checkpoint if checkpoint is not None else Checkpoint(ckpt_dir)
        if config is not None:
            self.config = config
        else:
            full = AutoConfig.from_pretrained(str(ckpt_dir))
            self.config = full.text_config if hasattr(full, "text_config") and full.text_config else full
        self.tc = self.config
        self.n_layers = self.tc.num_hidden_layers
        self.hidden = self.tc.hidden_size
        self.hc = self.tc.hc_count
        self.ple_layer = (self.tc.ple_layer_ids[0] - 1) if self.tc.ple_layer_ids else None
        widths = {self.hidden, 2 * self.hidden, self.tc.moe_intermediate_size,
                  self.tc.linear_num_value_heads * self.tc.linear_value_head_dim}
        geo = derive_geometry(sorted(widths), self.hidden)
        self.geometry = geo
        self.signs = make_signs(geo)
        log(f"geometry: widths={geo.widths} block={geo.block} group={geo.group}")
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
        self.rotary = Qwen4MoeTextRotaryEmbedding(self.tc).to(self.device, self.dtype)
        self.rotary.eval()
        self._kwargs_cache: dict = {}
        self._ple_emb: torch.Tensor | None = None
        self._ple_current: _CurrentEmb | None = None
        # preallocated expert Hessian buffers (allocated in quantize())
        self._h_gu: torch.Tensor | None = None
        self._h_gu_counts: torch.Tensor | None = None
        self._h_down: torch.Tensor | None = None
        self._h_down_counts: torch.Tensor | None = None

    # -- checkpoint -> module loading ------------------------------------
    def _load_into(self, module: torch.nn.Module, prefix: str, skip=()):
        missing = []
        for name, cur in list(module.named_parameters()) + list(module.named_buffers()):
            full = prefix + name
            if any(full.startswith(s) for s in skip):
                continue
            if full not in self.ckpt.weight_map:
                missing.append(full)
                continue
            with torch.no_grad():
                src = self.ckpt.get(full)
                new = src.to(device=self.device,
                             dtype=cur.dtype if cur.dtype != torch.int64 else src.dtype)
                try:
                    cur.data = new
                except RuntimeError:
                    # meta tensors reject set_data for some dtypes: replace in-place in the module dicts
                    parts = name.split(".")
                    parent = module
                    for part in parts[:-1]:
                        parent = parent._modules[part]
                    if parts[-1] in parent._parameters:
                        parent._parameters[parts[-1]] = torch.nn.Parameter(
                            new, requires_grad=cur.requires_grad)
                    else:
                        parent._buffers[parts[-1]] = new
        return missing

    def load_layer(self, li: int) -> torch.nn.Module:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer
        prefix = f"{TEXT_PREFIX}layers.{li}."
        is_ple = li == self.ple_layer
        tc_layer = self.tc
        if is_ple:
            # Build without PLE first: constructing the real PLE module would
            # allocate the 160M-row n-gram table (41 GB) on CPU.
            import copy
            tc_layer = copy.copy(self.tc)
            tc_layer.ple_layer_ids = []
        with _default_dtype(self.dtype):
            layer = Qwen4MoeTextDecoderLayer(tc_layer, li)
        missing = self._load_into(layer, prefix, skip=(prefix + "ple.",) if is_ple else ())
        still_meta = [n for n, t in list(layer.named_parameters()) + list(layer.named_buffers())
                      if t.device.type == "meta"]
        if still_meta:
            raise RuntimeError(f"layer {li}: {len(still_meta)} tensors left on meta, e.g. {still_meta[:4]}")
        if missing:
            self.log(f"  layer {li}: checkpoint-missing (kept init): {missing[:4]}")
        if is_ple:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextPLELayer
            with torch.device("meta"), _default_dtype(self.dtype):
                ple = Qwen4MoeTextPLELayer(self.tc, li, 0)
            self._load_into(ple, prefix + "ple.",
                            skip=(prefix + "ple.ple_embedding.ngram_embedding",))
            cur = _CurrentEmb(self.device)
            ple.ple_embedding.ngram_embedding = cur
            self._ple_current = cur
            still = [n for n, t in list(ple.named_parameters()) + list(ple.named_buffers())
                     if t.device.type == "meta"]
            if still:
                raise RuntimeError(f"PLE module: {len(still)} meta tensors left, e.g. {still[:4]}")
            ple.eval()
            for p in ple.parameters():
                p.requires_grad_(False)
            layer.ple = ple
        layer.eval()
        for p in layer.parameters():
            p.requires_grad_(False)
        return layer.to(self.device)

    def load_final_mixer(self):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual
        with _default_dtype(self.dtype):
            mixer = Qwen4MoeTextGatedResidual(self.tc, use_combine=False)
        missing = self._load_into(mixer, TEXT_PREFIX + "hyper_connection_mixer.")
        if missing:
            raise RuntimeError(f"final mixer missing {missing}")
        mixer.eval()
        return mixer.to(self.device)

    def load_embed(self) -> torch.Tensor:
        return self.ckpt.get(TEXT_PREFIX + "embed_tokens.weight").to(self.device)

    # -- per-batch kwargs --------------------------------------------------
    def make_kwargs(self, batch_ids: torch.Tensor):
        key = (batch_ids.shape[0], batch_ids.shape[1], str(batch_ids.device))
        if key in self._kwargs_cache:
            return self._kwargs_cache[key]
        from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
        b, s = batch_ids.shape
        dummy = torch.empty(b, s, self.hidden, device=self.device, dtype=self.dtype)
        mask_kwargs = {"config": self.tc, "inputs_embeds": dummy,
                       "attention_mask": None, "cache": None}
        attn_mask = create_compression_mask(**mask_kwargs)
        conv_mask = create_recurrent_attention_mask(**mask_kwargs)
        pos = torch.arange(s, device=self.device).view(1, 1, -1).expand(4, b, -1)[1:]
        with torch.no_grad():
            pos_emb = self.rotary(dummy, pos)
        kw = {"position_embeddings": pos_emb, "attention_mask": attn_mask,
              "conv_mask": conv_mask, "cache": None}
        self._kwargs_cache[key] = kw
        return kw

    def layer_forward(self, layer, x, batch_ids):
        kw = self.make_kwargs(batch_ids)
        out = layer(x, ple_input_ids=batch_ids.to(self.device), **kw)
        return out[0] if isinstance(out, tuple) else out

    # -- PLE embeddings ------------------------------------------------------
    def precompute_ple_embeddings(self, calib_ids: torch.Tensor):
        row_ids = ngram_row_ids(calib_ids, self.tc, ple_layer_index=0)
        prefix = f"{TEXT_PREFIX}layers.{self.ple_layer}.ple.ple_embedding.ngram_embedding."
        shard_names = sorted(
            (n for n in self.ckpt.weight_map if n.startswith(prefix) and ".shard_" in n),
            key=lambda n: int(n.rpartition("shard_")[2].partition(".")[0]))
        if not shard_names:
            shard_names = [prefix + "weight"]
        rows_per_shard = self.ckpt.get(shard_names[0]).shape[0]
        self.log(f"PLE: {len(shard_names)} shards x {rows_per_shard} rows; "
                 f"gathering {row_ids.numel()} rows")
        emb = gather_embeddings(row_ids, lambda s: self.ckpt.get(shard_names[s]),
                                rows_per_shard, device="cpu")
        self._ple_emb = emb.to(torch.bfloat16)
        del emb, row_ids
        _trim()
        return self._ple_emb

    # -- MoE capture ---------------------------------------------------------
    def _capture_experts(self, experts, h_gu, h_gu_counts, h_down, h_down_counts):
        """Instrument Experts.forward to accumulate per-expert Hessians into
        the preallocated CPU tensors while returning the exact output."""
        orig_forward = experts.forward

        def forward(hidden_states, top_k_index, top_k_weights):
            final = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = torch.nn.functional.one_hot(
                    top_k_index, experts.num_experts + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for expert_idx in expert_hit:
                e = int(expert_idx[0])
                if e == experts.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e])
                x = hidden_states[token_idx]
                with torch.no_grad():
                    hf = x.float()
                    h_gu[e] += (hf.T @ hf).cpu()
                    h_gu_counts[e] += x.shape[0]
                gate, up = torch.nn.functional.linear(x, experts.gate_up_proj[e]).chunk(2, dim=-1)
                act = experts.act_fn(gate) * up
                with torch.no_grad():
                    af = act.float()
                    h_down[e] += (af.T @ af).cpu()
                    h_down_counts[e] += act.shape[0]
                cur = torch.nn.functional.linear(act, experts.down_proj[e])
                cur = cur * top_k_weights[token_idx, top_k_pos, None]
                final.index_add_(0, token_idx, cur.to(final.dtype))
            return final

        experts.forward = forward
        return lambda: setattr(experts, "forward", orig_forward)

    # -- planning --------------------------------------------------------------
    def layer_groups(self, li: int):
        kind = self.tc.layer_types[li]
        if kind == "linear_attention":
            attn1 = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]
            attn2 = ["linear_attn.out_proj"]
        else:
            attn1 = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
            attn2 = ["self_attn.o_proj"]
        moe_gu = ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"]
        moe_down = ["mlp.shared_expert.down_proj"]
        return [attn1, attn2, moe_gu, moe_down]

    # -- main loop ---------------------------------------------------------------
    @torch.no_grad()
    def quantize(self, calib_ids: torch.Tensor, out_dir: str | Path, *,
                 batch: int = 8, damp: float = 0.01, impl: str = "fwht",
                 stop_after: int | None = None, resume: bool = True):
        out_dir = Path(out_dir)
        (out_dir / "layers").mkdir(parents=True, exist_ok=True)
        n_blocks, seq = calib_ids.shape
        ranges = [(i, min(i + batch, n_blocks)) for i in range(0, n_blocks, batch)]
        # single preallocated activation tensor [n_blocks, seq, hc*hidden]
        inps = torch.empty(n_blocks, seq, self.hc * self.hidden, dtype=torch.bfloat16)
        embed = self.load_embed()
        for lo, hi in ranges:
            inps[lo:hi] = embed[calib_ids[lo:hi].to(self.device)].repeat(1, 1, self.hc).cpu()
        del embed
        _trim()
        if self.ple_layer is not None:
            self.precompute_ple_embeddings(calib_ids)
        E, H, I = self.tc.num_experts, self.hidden, self.tc.moe_intermediate_size
        self._h_gu = torch.zeros(E, H, H, dtype=torch.float32)
        self._h_gu_counts = torch.zeros(E, dtype=torch.int64)
        self._h_down = torch.zeros(E, I, I, dtype=torch.float32)
        self._h_down_counts = torch.zeros(E, dtype=torch.int64)
        n_done = 0
        for li in range(self.n_layers):
            t0 = time.time()
            save_path = out_dir / "layers" / f"{li:04d}.safetensors"
            if resume and save_path.exists():
                from openbonsai.formats.state import load_state
                st = load_state(save_path)
                n_done += len(st.tensors)
                layer = self.load_layer(li)
                self._apply_state(layer, li, st.tensors)
                del st
                _trim()
                inps = self._forward_all(layer, inps, calib_ids, ranges, li)
                del layer
                torch.cuda.empty_cache()
                _trim()
                self.log(f"layer {li}: resumed from {save_path.name}")
                continue
            layer = self.load_layer(li)
            result, report = self._quantize_layer(
                layer, li, inps, calib_ids, ranges, damp=damp, impl=impl)
            tensors = result
            n_done += len(tensors)
            report_path = out_dir / "layers" / f"{li:04d}.report.json"
            report_path.write_text(json.dumps(
                {"layer": li, "seconds": time.time() - t0, **report}, indent=2))
            self.log(f"  layer {li} report: {report['expert_tokens']} "
                     f"identity_fallbacks={report['identity_fallbacks']}")
            st = TernaryState(tensors, {w: self.signs[w] for w in
                                        {t.shape[1] for t in tensors.values()}},
                              self.geometry.block, self.geometry.group,
                              {"stage": "streaming-gptq", "layer": li})
            save_state(save_path, st)
            del st, tensors
            _trim()
            inps = self._forward_all(layer, inps, calib_ids, ranges, li)
            del layer
            torch.cuda.empty_cache()
            _trim()
            self.log(f"layer {li} done in {time.time() - t0:.1f}s")
            if stop_after is not None and li >= stop_after:
                raise KeyboardInterrupt(f"stopped after layer {li}")
        return n_done, inps, calib_ids, ranges

    def _apply_state(self, layer, li, tensors):
        from openbonsai.core.ternary import dense_weight
        mods = {n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        for key, t in tensors.items():
            rel = key.split(".", 2)[2] if key.startswith(f"layers.{li}.") else key
            signs = self.signs[t.shape[1]]
            w = dense_weight(t.codes, t.scales, signs, self.geometry.block,
                             device=self.device, dtype=torch.float32)
            if rel == "mlp.experts.gate_up_proj":
                e_count, two_i, h = layer.mlp.experts.gate_up_proj.shape
                layer.mlp.experts.gate_up_proj.data.copy_(
                    w.view(e_count, two_i, h).to(layer.mlp.experts.gate_up_proj.dtype))
            elif rel == "mlp.experts.down_proj":
                e_count, h, i = layer.mlp.experts.down_proj.shape
                layer.mlp.experts.down_proj.data.copy_(
                    w.view(e_count, h, i).to(layer.mlp.experts.down_proj.dtype))
            else:
                mods[rel].weight.data.copy_(w.to(mods[rel].weight.dtype))
            del w

    @torch.no_grad()
    def _forward_all(self, layer, inps, calib_ids, ranges, li):
        out = torch.empty_like(inps)
        for lo, hi in ranges:
            if li == self.ple_layer:
                self._ple_current.current = self._ple_emb[lo:hi].to(self.device)
            out[lo:hi] = self.layer_forward(
                layer, inps[lo:hi].to(self.device), calib_ids[lo:hi]).cpu()
        if li == self.ple_layer:
            self._ple_current.current = None
        del inps
        _trim()
        return out

    def _quantize_layer(self, layer, li, inps, calib_ids, ranges, *, damp, impl):
        mods = {n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        out: dict[str, TernaryTensor] = {}
        report: dict = {"stats": {}, "expert_tokens": {}, "identity_fallbacks": 0}
        groups = self.layer_groups(li)
        for gi, group_names in enumerate(groups):
            hs: dict[str, Hessian] = {n: Hessian() for n in group_names}
            handles = []
            for n in group_names:
                def make_hook(name):
                    def hook(mod, args):
                        hs[name].add(args[0])
                    return hook
                handles.append(mods[n].register_forward_pre_hook(make_hook(n)))
            restore = None
            is_moe_gu = gi == 2
            is_moe_down = gi == 3
            if is_moe_gu or is_moe_down:
                self._h_gu.zero_(); self._h_gu_counts.zero_()
                self._h_down.zero_(); self._h_down_counts.zero_()
                restore = self._capture_experts(
                    layer.mlp.experts, self._h_gu, self._h_gu_counts,
                    self._h_down, self._h_down_counts)
            try:
                for lo, hi in ranges:
                    if li == self.ple_layer:
                        self._ple_current.current = self._ple_emb[lo:hi].to(self.device)
                    self.layer_forward(layer, inps[lo:hi].to(self.device), calib_ids[lo:hi])
                if li == self.ple_layer:
                    self._ple_current.current = None
            finally:
                for hd in handles:
                    hd.remove()
                if restore is not None:
                    restore()
            for n in group_names:
                lin = mods[n]
                h_mean = hs[n].mean().to(self.device)
                codes, scales, w_new, stats = quantize_linear(
                    lin.weight, h_mean, self.signs[lin.in_features],
                    self.geometry.block, group=self.geometry.group, damp=damp, impl=impl)
                lin.weight.data.copy_(w_new.to(lin.weight.dtype))
                out[f"layers.{li}.{n}"] = TernaryTensor(codes.cpu(), scales.cpu())
                report["stats"][n] = {k: float(v) for k, v in stats.items()}
                del h_mean, w_new, codes, scales
            if is_moe_gu:
                experts = layer.mlp.experts
                all_codes, all_scales, rels, hrels = [], [], [], []
                for e in range(experts.num_experts):
                    cnt = int(self._h_gu_counts[e])
                    w = experts.gate_up_proj[e]
                    if cnt == 0:
                        h_mean = torch.eye(w.shape[1], device=self.device)
                        report["identity_fallbacks"] += 1
                    else:
                        h_mean = (self._h_gu[e] / cnt).to(self.device)
                    codes, scales, w_new, st = quantize_linear(
                        w, h_mean, self.signs[w.shape[1]], self.geometry.block,
                        group=self.geometry.group, damp=damp, impl=impl)
                    experts.gate_up_proj.data[e].copy_(w_new.to(w.dtype))
                    all_codes.append(codes.cpu()); all_scales.append(scales.cpu())
                    rels.append(float(st["rel_mse"])); hrels.append(float(st["h_rel_err"]))
                    del h_mean, w_new, codes, scales
                out[f"layers.{li}.mlp.experts.gate_up_proj"] = TernaryTensor(
                    torch.cat(all_codes, 0), torch.cat(all_scales, 0))
                del all_codes, all_scales
                report["stats"]["mlp.experts.gate_up_proj"] = {
                    "rel_mse_mean": sum(rels) / len(rels), "h_rel_err_mean": sum(hrels) / len(hrels)}
                cnts = self._h_gu_counts.tolist()
                report["expert_tokens"]["gate_up"] = {
                    "min": min(cnts), "max": max(cnts), "zeros": sum(1 for c in cnts if c == 0)}
            if is_moe_down:
                experts = layer.mlp.experts
                all_codes, all_scales, rels, hrels = [], [], [], []
                for e in range(experts.num_experts):
                    cnt = int(self._h_down_counts[e])
                    w = experts.down_proj[e]
                    if cnt == 0:
                        h_mean = torch.eye(w.shape[1], device=self.device)
                        report["identity_fallbacks"] += 1
                    else:
                        h_mean = (self._h_down[e] / cnt).to(self.device)
                    codes, scales, w_new, st = quantize_linear(
                        w, h_mean, self.signs[w.shape[1]], self.geometry.block,
                        group=self.geometry.group, damp=damp, impl=impl)
                    experts.down_proj.data[e].copy_(w_new.to(w.dtype))
                    all_codes.append(codes.cpu()); all_scales.append(scales.cpu())
                    rels.append(float(st["rel_mse"])); hrels.append(float(st["h_rel_err"]))
                    del h_mean, w_new, codes, scales
                out[f"layers.{li}.mlp.experts.down_proj"] = TernaryTensor(
                    torch.cat(all_codes, 0), torch.cat(all_scales, 0))
                del all_codes, all_scales
                report["stats"]["mlp.experts.down_proj"] = {
                    "rel_mse_mean": sum(rels) / len(rels), "h_rel_err_mean": sum(hrels) / len(hrels)}
                cnts = self._h_down_counts.tolist()
                report["expert_tokens"]["down"] = {
                    "min": min(cnts), "max": max(cnts), "zeros": sum(1 for c in cnts if c == 0)}
            del hs
            torch.cuda.empty_cache()
            _trim()
        return out, report

    @torch.no_grad()
    def quantize_endpoints(self, inps, calib_ids, ranges, out_dir, *,
                           damp: float = 0.01, impl: str = "fwht"):
        mixer = self.load_final_mixer()
        h_head = torch.zeros((self.hidden, self.hidden), dtype=torch.float32, device=self.device)
        count = 0
        for lo, hi in ranges:
            hn = mixer(inps[lo:hi].to(self.device)).float().reshape(-1, self.hidden)
            h_head += hn.T @ hn
            count += hn.shape[0]
        h_head /= max(count, 1)
        del mixer
        torch.cuda.empty_cache()
        head_w = self.ckpt.get("lm_head.weight")
        codes_h, scales_h, _ = quantize_rows(
            head_w, h_head, self.signs[self.hidden], self.geometry.block,
            group=self.geometry.group, damp=damp, impl=impl)
        del head_w, h_head
        w0 = self.ckpt.get(f"{TEXT_PREFIX}layers.0.attn_hyper_connection.hc_norm.weight").float()
        gain = (1.0 + w0.view(self.hc, self.hidden).mean(0)).to(self.device)
        h_emb = torch.diag(gain * gain)
        emb_w = self.ckpt.get(TEXT_PREFIX + "embed_tokens.weight")
        codes_e, scales_e, _ = quantize_rows(
            emb_w, h_emb, self.signs[self.hidden], self.geometry.block,
            group=self.geometry.group, damp=damp, impl=impl)
        del emb_w, h_emb, w0, gain
        tensors = {
            "lm_head": TernaryTensor(codes_h, scales_h),
            "embed_tokens": TernaryTensor(codes_e, scales_e),
        }
        st = TernaryState(tensors, {self.hidden: self.signs[self.hidden]},
                          self.geometry.block, self.geometry.group,
                          {"stage": "streaming-endpoints"})
        out_dir = Path(out_dir)
        (out_dir / "endpoints").mkdir(parents=True, exist_ok=True)
        save_state(out_dir / "endpoints" / "state.safetensors", st)
        _trim()
        return st
