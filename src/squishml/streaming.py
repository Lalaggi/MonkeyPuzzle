"""Layerwise-streaming GPTQ ternary quantizer for Qwen4-MoE.

The BF16 checkpoint (113.6 GB) cannot be resident in RAM (39 GiB) or
VRAM (12 GB), so this executor materializes one decoder layer at a
time on the GPU (a real layer is ~0.8B expert params ~1.6 GB BF16),
captures calibration activations through the already-quantized
prefix, GPTQ-rounds that layer's groups in data-flow order, saves the
ternary state for the layer, and unloads it. Activation tensors
between layers live on CPU ([blocks, 2048, hc*hidden] BF16).

Reference function = BF16 checkpoint *with* PLE enabled (Option F:
engram kept, streamed from SSD at inference). The PLE table itself is
never materialized: n-gram embeddings for calibration tokens are
precomputed shard-by-shard (squishml.ple) and the live PLE layer math
(norms/gates/conv) runs with real weights at layer 1.

Routed experts in transformers are fused 3D Parameters
(`mlp.experts.gate_up_proj` [E, 2*I, H], `down_proj` [E, H, I]), not
nn.Linears, so expert Hessian capture is custom: an instrumented
Experts.forward accumulates per-expert input second moments on CPU
while returning the exact original output.
"""
from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path


@contextlib.contextmanager
def _default_dtype(dtype):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)

import torch
from safetensors import safe_open
from transformers import AutoConfig

from openbonsai.core.geometry import derive_geometry, make_signs
from openbonsai.core.gptq import Hessian, quantize_linear, quantize_rows
from openbonsai.formats.state import TernaryState, TernaryTensor, save_state

from .ple import gather_embeddings, ngram_row_ids

TEXT_PREFIX = "model.language_model."

# Modules kept precise (never ternary) -- relative names inside a decoder layer.
KEEP_PATTERNS = (
    "linear_attn.in_proj_a", "linear_attn.in_proj_b",
    "self_attn.indexer.", "mlp.gate", "mlp.shared_expert_gate",
    "attn_hyper_connection.", "mlp_hyper_connection.", "ple.",
)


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


class _CurrentEmb(torch.nn.Module):
    """Stand-in for the n-gram Embedding table during layer-1 capture.

    NGramEmbedding.forward computes row ids itself, then calls
    `self.ngram_embedding(ids)`; we return the precomputed embeddings
    for the current batch instead of gathering from a 41 GB table.
    """

    def __init__(self, device):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(0, device=device), requires_grad=False)
        self.current: torch.Tensor | None = None  # [B, S, ple_embed_dim]

    def forward(self, ids):
        emb = self.current
        if emb is None:
            raise RuntimeError("PLE current embeddings not set for this batch")
        # NGramEmbedding.forward flattens the last two dims; return [B, S, H, D]
        return emb.view(*ids.shape, emb.shape[-1] // ids.shape[-1]).to(device=ids.device)


class DictCheckpoint:
    """In-memory checkpoint with the Checkpoint interface (tiny tests)."""

    def __init__(self, state_dict: dict[str, torch.Tensor]):
        self.sd = state_dict
        self.weight_map = {k: "mem" for k in state_dict}

    def get(self, name: str) -> torch.Tensor:
        return self.sd[name]

    def names(self, prefix: str) -> list[str]:
        return [n for n in self.sd if n.startswith(prefix)]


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
        # rotation geometry from the widths we will rotate
        widths = {self.hidden, 2 * self.hidden, self.tc.moe_intermediate_size,
                  self.tc.linear_num_value_heads * self.tc.linear_value_head_dim}
        geo = derive_geometry(sorted(widths), self.hidden)
        self.geometry = geo
        self.signs = make_signs(geo)
        log(f"geometry: widths={geo.widths} block={geo.block} group={geo.group}")
        # rotary module (no weights; computed buffers)
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
        self.rotary = Qwen4MoeTextRotaryEmbedding(self.tc).to(self.device, self.dtype)
        self.rotary.eval()
        self._kwargs_cache: dict = {}
        self._ple_emb: torch.Tensor | None = None  # CPU [n_blocks, S, ple_dim]

    # -- checkpoint -> module loading ------------------------------------
    def _load_into(self, module: torch.nn.Module, prefix: str, skip=()):
        """Copy checkpoint tensors into a meta-built module (by name)."""
        missing = []
        params = dict(module.named_parameters())
        buffers = dict(module.named_buffers())
        for name, tensor in list(params.items()) + list(buffers.items()):
            full = prefix + name
            if any(full.startswith(s) for s in skip):
                continue
            if full not in self.ckpt.weight_map:
                missing.append(full)
                continue
            with torch.no_grad():
                src = self.ckpt.get(full)
                cur = params.get(name, buffers.get(name))
                cur.data = src.to(device=self.device, dtype=cur.dtype if cur.dtype != torch.int64 else src.dtype)
        return missing

    def load_layer(self, li: int) -> torch.nn.Module:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer
        with _default_dtype(self.dtype):
            layer = Qwen4MoeTextDecoderLayer(self.tc, li)
        prefix = f"{TEXT_PREFIX}layers.{li}."
        skip = ()
        if li == self.ple_layer:
            # never materialize the n-gram table; replaced below by _CurrentEmb
            skip = (prefix + "ple.ple_embedding.ngram_embedding",)
        missing = self._load_into(layer, prefix, skip=skip)
        # buffers created on meta (e.g. rotary inv_freq inside attn) need real values
        still_meta = [n for n, t in list(layer.named_parameters()) + list(layer.named_buffers())
                      if t.device.type == "meta"]
        if still_meta:
            raise RuntimeError(f"layer {li}: {len(still_meta)} tensors left on meta, e.g. {still_meta[:4]}")
        if missing:
            self.log(f"  layer {li}: checkpoint-missing (kept meta/zero): {missing[:4]}")
        layer.eval()
        for p in layer.parameters():
            p.requires_grad_(False)
        if li == self.ple_layer:
            cur = _CurrentEmb(self.device)
            layer.ple.ple_embedding.ngram_embedding = cur
            self._ple_current = cur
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
        """[n_blocks, S, ple_embed_dim] CPU bf16 for all calibration tokens."""
        row_ids = ngram_row_ids(calib_ids, self.tc, ple_layer_index=0)
        prefix = f"{TEXT_PREFIX}layers.{self.ple_layer}.ple.ple_embedding.ngram_embedding."
        shard_names = sorted(
            (n for n in self.ckpt.weight_map if n.startswith(prefix) and ".shard_" in n),
            key=lambda n: int(n.rpartition("shard_")[2].partition(".")[0]))
        if not shard_names:  # single-table checkpoint (tiny tests)
            shard_names = [prefix + "weight"]
        rows_per_shard = self.ckpt.get(shard_names[0]).shape[0]
        self.log(f"PLE: {len(shard_names)} shards x {rows_per_shard} rows; "
                 f"gathering {row_ids.numel()} rows")
        emb = gather_embeddings(row_ids, lambda s: self.ckpt.get(shard_names[s]),
                                rows_per_shard, device="cpu")
        self._ple_emb = emb.to(torch.bfloat16)
        return self._ple_emb

    # -- MoE capture ---------------------------------------------------------
    def _capture_experts(self, experts, h_gu: dict, h_down: dict, batch_tokens: int):
        """Instrument Experts.forward to accumulate per-expert Hessians on CPU.

        Returns a restore callable. h_gu[e] accumulates sum of x x^T (fp32 CPU),
        h_down[e] accumulates sum of act(gate)*up outer products.
        """
        orig_forward = experts.forward
        device = self.device

        def forward(hidden_states, top_k_index, top_k_weights):
            final = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = torch.nn.functional.one_hot(top_k_index, num_experts_plus_one(experts))
                expert_mask = expert_mask.permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for expert_idx in expert_hit:
                e = int(expert_idx[0])
                if e == experts.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e])
                x = hidden_states[token_idx]
                with torch.no_grad():
                    hf = x.float()
                    if e not in h_gu:
                        h_gu[e] = [torch.zeros((x.shape[1], x.shape[1])), 0]
                    h_gu[e][0] += (hf.T @ hf).cpu()
                    h_gu[e][1] += x.shape[0]
                gate, up = torch.nn.functional.linear(x, experts.gate_up_proj[e]).chunk(2, dim=-1)
                act = experts.act_fn(gate) * up
                with torch.no_grad():
                    af = act.float()
                    if e not in h_down:
                        h_down[e] = [torch.zeros((act.shape[1], act.shape[1])), 0]
                    h_down[e][0] += (af.T @ af).cpu()
                    h_down[e][1] += act.shape[0]
                cur = torch.nn.functional.linear(act, experts.down_proj[e])
                cur = cur * top_k_weights[token_idx, top_k_pos, None]
                final.index_add_(0, token_idx, cur.to(final.dtype))
            return final

        experts.forward = forward
        return lambda: setattr(experts, "forward", orig_forward)

    # -- planning --------------------------------------------------------------
    def layer_groups(self, li: int):
        """Ordered GPTQ groups of relative Linear names (shared expert included;
        routed experts handled as fused tensors, listed separately)."""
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
        batches = [calib_ids[i:i + batch] for i in range(0, n_blocks, batch)]
        embed = self.load_embed()
        # layer-0 inputs: embedded, repeated over hyper-connection streams
        inps = [(embed[b.to(self.device)].repeat(1, 1, self.hc).cpu()) for b in batches]
        del embed
        if self.ple_layer is not None:
            self.precompute_ple_embeddings(calib_ids)
        states: dict[str, TernaryTensor] = {}
        for li in range(self.n_layers):
            t0 = time.time()
            save_path = out_dir / "layers" / f"{li:04d}.safetensors"
            if resume and save_path.exists():
                from openbonsai.formats.state import load_state
                st = load_state(save_path)
                states.update(st.tensors)
                # re-apply quantized weights is unnecessary if we reload the
                # BF16 layer below and replace with dequantized values:
                layer = self.load_layer(li)
                self._apply_state(layer, li, st.tensors)
                inps = self._forward_all(layer, inps, batches, li)
                del layer
                torch.cuda.empty_cache()
                self.log(f"layer {li}: resumed from {save_path.name}")
                continue
            layer = self.load_layer(li)
            result, report = self._quantize_layer(layer, li, inps, batches, damp=damp, impl=impl)
            tensors = {k: v for k, v in result.items()}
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
            states.update(tensors)
            inps = self._forward_all(layer, inps, batches, li)
            del layer
            torch.cuda.empty_cache()
            self.log(f"layer {li} done in {time.time() - t0:.1f}s "
                     f"({len(tensors)} tensors)")
            if stop_after is not None and li >= stop_after:
                raise KeyboardInterrupt(f"stopped after layer {li}")
        return states, inps, batches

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

    def _forward_all(self, layer, inps, batches, li):
        if li == self.ple_layer:
            outs = []
            for bi, (x, b) in enumerate(zip(inps, batches)):
                self._ple_current.current = self._ple_emb[bi * b.shape[0]:(bi + 1) * b.shape[0]].to(self.device)
                outs.append(self.layer_forward(layer, x.to(self.device), b).cpu())
            self._ple_current.current = None
            return outs
        return [self.layer_forward(layer, x.to(self.device), b).cpu()
                for x, b in zip(inps, batches)]

    def _quantize_layer(self, layer, li, inps, batches, *, damp, impl):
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
            h_gu: dict = {}
            h_down: dict = {}
            if is_moe_gu or is_moe_down:
                restore = self._capture_experts(layer.mlp.experts, h_gu, h_down, 0)
            try:
                if li == self.ple_layer:
                    for bi, (x, b) in enumerate(zip(inps, batches)):
                        self._ple_current.current = self._ple_emb[
                            bi * b.shape[0]:(bi + 1) * b.shape[0]].to(self.device)
                        self.layer_forward(layer, x.to(self.device), b)
                    self._ple_current.current = None
                else:
                    for x, b in zip(inps, batches):
                        self.layer_forward(layer, x.to(self.device), b)
            finally:
                for hd in handles:
                    hd.remove()
                if restore is not None:
                    restore()
            # quantize the group's Linears
            for n in group_names:
                lin = mods[n]
                h_mean = hs[n].mean().to(self.device)
                codes, scales, w_new, stats = quantize_linear(
                    lin.weight, h_mean, self.signs[lin.in_features],
                    self.geometry.block, group=self.geometry.group, damp=damp, impl=impl)
                lin.weight.data.copy_(w_new.to(lin.weight.dtype))
                out[f"layers.{li}.{n}"] = TernaryTensor(codes.cpu(), scales.cpu())
                report["stats"][n] = {k: float(v) for k, v in stats.items()}
                del h_mean, w_new
            # quantize fused experts for MoE groups
            if is_moe_gu:
                experts = layer.mlp.experts
                all_codes, all_scales = [], []
                rels, hrels = [], []
                for e in range(experts.num_experts):
                    h_sum, cnt = h_gu.get(e, (None, 0))
                    w = experts.gate_up_proj[e]
                    if cnt == 0:
                        # no calibration tokens routed: fall back to identity Hessian
                        h_mean = torch.eye(w.shape[1], device=self.device)
                        report["identity_fallbacks"] += 1
                    else:
                        h_mean = (h_sum / cnt).to(self.device)
                    codes, scales, w_new, st = quantize_linear(
                        w, h_mean, self.signs[w.shape[1]], self.geometry.block,
                        group=self.geometry.group, damp=damp, impl=impl)
                    experts.gate_up_proj.data[e].copy_(w_new.to(w.dtype))
                    all_codes.append(codes.cpu()); all_scales.append(scales.cpu())
                    rels.append(float(st["rel_mse"])); hrels.append(float(st["h_rel_err"]))
                    del h_mean, w_new
                out[f"layers.{li}.mlp.experts.gate_up_proj"] = TernaryTensor(
                    torch.cat(all_codes, 0), torch.cat(all_scales, 0))
                del all_codes, all_scales
                report["stats"]["mlp.experts.gate_up_proj"] = {
                    "rel_mse_mean": sum(rels) / len(rels), "h_rel_err_mean": sum(hrels) / len(hrels)}
                cnts = [h_gu.get(e, (None, 0))[1] for e in range(experts.num_experts)]
                report["expert_tokens"]["gate_up"] = {
                    "min": min(cnts), "max": max(cnts),
                    "zeros": sum(1 for c in cnts if c == 0)}
            if is_moe_down:
                experts = layer.mlp.experts
                all_codes, all_scales = [], []
                rels, hrels = [], []
                for e in range(experts.num_experts):
                    h_sum, cnt = h_down.get(e, (None, 0))
                    w = experts.down_proj[e]
                    if cnt == 0:
                        h_mean = torch.eye(w.shape[1], device=self.device)
                        report["identity_fallbacks"] += 1
                    else:
                        h_mean = (h_sum / cnt).to(self.device)
                    codes, scales, w_new, st = quantize_linear(
                        w, h_mean, self.signs[w.shape[1]], self.geometry.block,
                        group=self.geometry.group, damp=damp, impl=impl)
                    experts.down_proj.data[e].copy_(w_new.to(w.dtype))
                    all_codes.append(codes.cpu()); all_scales.append(scales.cpu())
                    rels.append(float(st["rel_mse"])); hrels.append(float(st["h_rel_err"]))
                    del h_mean, w_new
                out[f"layers.{li}.mlp.experts.down_proj"] = TernaryTensor(
                    torch.cat(all_codes, 0), torch.cat(all_scales, 0))
                del all_codes, all_scales
                report["stats"]["mlp.experts.down_proj"] = {
                    "rel_mse_mean": sum(rels) / len(rels), "h_rel_err_mean": sum(hrels) / len(hrels)}
                cnts = [h_down.get(e, (None, 0))[1] for e in range(experts.num_experts)]
                report["expert_tokens"]["down"] = {
                    "min": min(cnts), "max": max(cnts),
                    "zeros": sum(1 for c in cnts if c == 0)}
            del h_gu, h_down, hs
            torch.cuda.empty_cache()
        return out, report


def num_experts_plus_one(experts) -> int:
    return experts.num_experts + 1


# -- endpoints (added to StreamQuantizer) -----------------------------------
def _quantize_endpoints(self, inps, batches, out_dir, *, damp=0.01, impl="fwht"):
    """Ternary lm_head (GPTQ on final-mixer outputs) and token embedding
    (GPTQ with diag(gain^2) Hessian from layer 0's first hyper-connection
    norm, averaged over hyper-connection groups). Saves
    endpoints/state.safetensors; returns the state."""
    from openbonsai.formats.state import save_state as _save_state
    mixer = self.load_final_mixer()
    h_head = torch.zeros((self.hidden, self.hidden), dtype=torch.float32, device=self.device)
    count = 0
    with torch.no_grad():
        for x, b in zip(inps, batches):
            hn = mixer(x.to(self.device)).float().reshape(-1, self.hidden)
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
    # embedding gain: layer0 attn hc_norm weight [hc*hidden], zero-centered
    w0 = self.ckpt.get(f"{TEXT_PREFIX}layers.0.attn_hyper_connection.hc_norm.weight").float()
    gain = (1.0 + w0.view(self.hc, self.hidden).mean(0)).to(self.device)
    h_emb = torch.diag(gain * gain)
    emb_w = self.ckpt.get(TEXT_PREFIX + "embed_tokens.weight")
    codes_e, scales_e, _ = quantize_rows(
        emb_w, h_emb, self.signs[self.hidden], self.geometry.block,
        group=self.geometry.group, damp=damp, impl=impl)
    tensors = {
        "lm_head": TernaryTensor(codes_h, scales_h),
        "embed_tokens": TernaryTensor(codes_e, scales_e),
    }
    st = TernaryState(tensors, {self.hidden: self.signs[self.hidden]},
                      self.geometry.block, self.geometry.group,
                      {"stage": "streaming-endpoints"})
    out_dir = Path(out_dir)
    (out_dir / "endpoints").mkdir(parents=True, exist_ok=True)
    _save_state(out_dir / "endpoints" / "state.safetensors", st)
    return st


StreamQuantizer.quantize_endpoints = _quantize_endpoints
