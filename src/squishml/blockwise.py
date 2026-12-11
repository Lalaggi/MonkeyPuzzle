"""Blockwise scale distillation (Phase 5b pilot).

For each decoder layer (sequentially, streaming like the GPTQ executor):
  - teacher: BF16 layer from the checkpoint (frozen, no grad)
  - student: same layer with quantized Linears replaced by TernaryLinear
    (codes frozen, per-group scales trainable via log-multipliers) and
    fused experts replaced by FusedExpertsStudent (same scheme).
Loss is output MSE student vs teacher on the same inputs (outputs of the
already-trained quantized prefix on calibration tokens). After training,
refined FP16 scales are written back into a copy of the GPTQ state —
codes untouched, so the artifact format/runtime are unchanged.

This is not full QAT (weights/codes do not move) and not end-to-end
distillation (loss is per-layer activation matching, not final logits);
it is the hardware-feasible middle ground (see docs/FEASIBILITY.md).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from openbonsai.core.hadamard import normalized_hadamard
from openbonsai.core.ternary import TernaryLinear, shared_hadamard
from openbonsai.formats.state import TernaryState, TernaryTensor, load_state, save_state

from .streaming import StreamQuantizer, TEXT_PREFIX, _trim


class FusedExpertsStudent(torch.nn.Module):
    """Routed experts with frozen ternary codes and trainable scales.

    Mirrors Qwen4MoeTextExperts.forward arithmetic in the rotated basis:
    y = (C*s)(R x) per expert, R = blockdiag(H) diag(signs).
    """

    def __init__(self, codes_gu, scales_gu, codes_down, scales_down,
                 signs_h, signs_i, block: int, group: int):
        super().__init__()
        # codes_gu [E, 2I, H], scales_gu [E, 2I, H/group] (fp16)
        # codes_down [E, H, I], scales_down [E, H, I/group]
        self.num_experts, two_i, hidden = codes_gu.shape
        self.intermediate_dim = two_i // 2
        self.hidden_dim = hidden
        self.block = block
        self.group = group
        self.register_buffer("codes_gu", codes_gu.to(torch.int8), persistent=False)
        self.register_buffer("codes_down", codes_down.to(torch.int8), persistent=False)
        self.register_buffer("s0_gu", scales_gu.float(), persistent=False)
        self.register_buffer("s0_down", scales_down.float(), persistent=False)
        self.register_buffer("signs_h", signs_h.to(torch.bfloat16), persistent=False)
        self.register_buffer("signs_i", signs_i.to(torch.bfloat16), persistent=False)
        self.log_mult_gu = torch.nn.Parameter(torch.zeros_like(self.s0_gu))
        self.log_mult_down = torch.nn.Parameter(torch.zeros_like(self.s0_down))

    def _deq(self, codes, s0, log_mult, e):
        s = (s0[e] * torch.exp(log_mult[e])).to(torch.bfloat16)
        c = codes[e].to(torch.bfloat16)
        g = c.shape[1] // s.shape[1]
        return (c.view(c.shape[0], -1, g) * s[..., None]).view(c.shape)

    def _rotate(self, x, signs):
        return normalized_hadamard(x * signs, self.block)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(
                top_k_index, self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            e = int(expert_idx[0])
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            x = hidden_states[token_idx]
            xr = self._rotate(x, self.signs_h)
            gu = F.linear(xr, self._deq(self.codes_gu, self.s0_gu, self.log_mult_gu, e))
            gate, up = gu.chunk(2, dim=-1)
            act = F.silu(gate) * up
            ar = self._rotate(act, self.signs_i)
            cur = F.linear(ar, self._deq(self.codes_down, self.s0_down, self.log_mult_down, e))
            cur = cur * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, cur.to(final.dtype))
        return final

    def refined_scales(self):
        gu = (self.s0_gu * torch.exp(self.log_mult_gu)).half().cpu()
        down = (self.s0_down * torch.exp(self.log_mult_down)).half().cpu()
        E, two_i, H = self.codes_gu.shape
        G = gu.shape[2]
        Gd = down.shape[2]
        out_gu = gu.view(E * two_i, G).contiguous()
        out_down = down.view(E * self.codes_down.shape[1], Gd).contiguous()
        return out_gu, out_down


class BlockwiseTrainer(StreamQuantizer):
    def __init__(self, *args, keep_hf_patterns=(), **kw):
        super().__init__(*args, **kw)
        # HF relative-name substrings whose Linears stay BF16 frozen in the
        # student (mixed-precision families: ssm_out, attn_output, shared expert)
        self.keep_hf_patterns = tuple(keep_hf_patterns)

    def _student_layer(self, li: int, state_tensors: dict):
        """BF16 layer copy with quantized modules swapped for ternary ones."""
        student = self.load_layer(li)
        student_cur = self._ple_current if li == self.ple_layer else None
        h = shared_hadamard(self.geometry.block, self.device)
        trainables = []
        fused = None
        mods = {n: m for n, m in student.named_modules() if isinstance(m, torch.nn.Linear)}
        for key, t in sorted(state_tensors.items()):
            rel = key.split(".", 2)[2] if key.startswith(f"layers.{li}.") else key
            if rel in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
                continue
            if any(p in rel for p in self.keep_hf_patterns):
                continue  # stays BF16 frozen in student; refined state keeps v3 scales (unused by exporter for kept tensors)
            lin = mods[rel]
            tern = TernaryLinear(
                t.codes.to(self.device), t.scales.to(self.device),
                self.signs[t.shape[1]].to(self.device), self.geometry.block, h,
                bias=lin.bias)
            # navigate to parent and swap
            parent = student
            parts = rel.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], tern)
            trainables.append(tern.log_mult)
        # fused experts
        E = self.tc.num_experts
        I = self.tc.moe_intermediate_size
        H = self.hidden
        gu = state_tensors[f"layers.{li}.mlp.experts.gate_up_proj"]
        dn = state_tensors[f"layers.{li}.mlp.experts.down_proj"]
        fused = FusedExpertsStudent(
            gu.codes.view(E, 2 * I, H).to(self.device), gu.scales.view(E, 2 * I, H // self.geometry.group).to(self.device),
            dn.codes.view(E, H, I).to(self.device), dn.scales.view(E, H, I // self.geometry.group).to(self.device),
            self.signs[H].to(self.device), self.signs[I].to(self.device),
            self.geometry.block, self.geometry.group)
        student.mlp.experts = fused
        trainables += [fused.log_mult_gu, fused.log_mult_down]
        for p in student.parameters():
            p.requires_grad_(False)
        for p in trainables:
            p.requires_grad_(True)
        return student, trainables, fused, student_cur

    @torch.no_grad()
    def _teacher_forward(self, teacher, x, ids, li, lo, hi):
        if li == self.ple_layer:
            self._teacher_cur.current = self._ple_emb[lo:hi].to(self.device)
        return self.layer_forward(teacher, x, ids)

    def train_layer(self, li: int, inps, calib_ids, ranges, state_tensors, *,
                    steps: int = 30, lr: float = 2e-3, seed: int = 1234 + 0):
        teacher = self.load_layer(li)
        self._teacher_cur = self._ple_current if li == self.ple_layer else None
        student, params, fused, _student_cur = self._student_layer(li, state_tensors)
        # _student_layer called load_layer again: self._ple_current now student's
        student_cur = self._ple_current if li == self.ple_layer else None
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
        order = list(ranges)
        gen = torch.Generator().manual_seed(seed + li)
        perm = torch.randperm(len(order), generator=gen).tolist()
        order = [order[i] for i in perm]
        losses = []
        for step in range(steps):
            lo, hi = order[step % len(order)]
            x = inps[lo:hi].to(self.device)
            ids = calib_ids[lo:hi]
            with torch.no_grad():
                if li == self.ple_layer:
                    self._teacher_cur.current = self._ple_emb[lo:hi].to(self.device)
                y_t = self.layer_forward(teacher, x, ids)
            if li == self.ple_layer:
                student_cur.current = self._ple_emb[lo:hi].to(self.device)
            y_s = self.layer_forward(student, x, ids)
            # per-token relative error (OpenBonsai refine loss):
            # ||y-t||^2 / max(||t||^2, floor) averaged over tokens
            yf, tf = y_s.float(), y_t.float()
            num = (yf - tf).pow(2).sum(-1)
            den = tf.pow(2).sum(-1)
            floor = (1e-6 * den.mean()).clamp_min(torch.finfo(torch.float32).tiny)
            loss = (num / torch.maximum(den, floor)).mean()
            del yf, tf, num, den
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            if (step + 1) % 25 == 0:
                self.log(f"  L{li} step {step+1}/{steps} rel_loss={losses[-1]:.5f}")
            del x, y_t, y_s, loss
        # extract refined scales into a new state (codes unchanged)
        refined = {}
        mods = {n: m for n, m in student.named_modules() if isinstance(m, TernaryLinear)}
        for key, t in state_tensors.items():
            rel = key.split(".", 2)[2] if key.startswith(f"layers.{li}.") else key
            if rel == "mlp.experts.gate_up_proj":
                continue
            if rel == "mlp.experts.down_proj":
                continue
            if any(p in rel for p in self.keep_hf_patterns):
                refined[key] = t  # kept precise: exporter ignores state scales for these
                continue
            tern = mods[rel]
            refined[key] = TernaryTensor(t.codes.cpu().contiguous(),
                                          tern.scales().detach().half().cpu().contiguous())
        gu_scales, down_scales = fused.refined_scales()
        refined[f"layers.{li}.mlp.experts.gate_up_proj"] = TernaryTensor(
            state_tensors[f"layers.{li}.mlp.experts.gate_up_proj"].codes.cpu().contiguous(), gu_scales)
        refined[f"layers.{li}.mlp.experts.down_proj"] = TernaryTensor(
            state_tensors[f"layers.{li}.mlp.experts.down_proj"].codes.cpu().contiguous(), down_scales)
        inps_next = self._forward_all(student, inps, calib_ids, ranges, li)
        del teacher, student, fused, opt
        torch.cuda.empty_cache()
        _trim()
        report = {
            "layer": li, "steps": steps, "lr": lr,
            "loss_first5": sum(losses[:5]) / max(1, min(5, len(losses))),
            "loss_last5": sum(losses[-5:]) / max(1, min(5, len(losses))),
            "losses": losses,
        }
        return refined, inps_next, report

    def run(self, calib_ids, in_dir: Path, out_dir: Path, layer_ids: list[int], *,
            steps: int = 30, lr: float = 2e-3, batch: int = 4):
        in_dir, out_dir = Path(in_dir), Path(out_dir)
        (out_dir / "layers").mkdir(parents=True, exist_ok=True)
        # start from a copy of all input states (untrained layers pass through)
        for f in (in_dir / "layers").glob("*.safetensors"):
            shutil.copy(f, out_dir / "layers" / f.name)
        if (in_dir / "endpoints").exists():
            (out_dir / "endpoints").mkdir(exist_ok=True)
            for f in (in_dir / "endpoints").glob("*.safetensors"):
                shutil.copy(f, out_dir / "endpoints" / f.name)
        n_blocks, seq = calib_ids.shape
        ranges = [(i, min(i + batch, n_blocks)) for i in range(0, n_blocks, batch)]
        inps = torch.empty(n_blocks, seq, self.hc * self.hidden, dtype=torch.bfloat16)
        embed = self.load_embed()
        for lo, hi in ranges:
            inps[lo:hi] = embed[calib_ids[lo:hi].to(self.device)].repeat(1, 1, self.hc).cpu()
        del embed
        _trim()
        if self.ple_layer is not None:
            self.precompute_ple_embeddings(calib_ids)
        last = max(layer_ids)
        reports = {}
        for li in range(last + 1):
            t0 = time.time()
            st = load_state(in_dir / "layers" / f"{li:04d}.safetensors")
            tensors = st.tensors
            if li in layer_ids:
                refined, inps, report = self.train_layer(
                    li, inps, calib_ids, ranges, tensors, steps=steps, lr=lr)
                new_st = TernaryState(refined, {w: self.signs[w] for w in
                                                {t.shape[1] for t in refined.values()}},
                                      self.geometry.block, self.geometry.group,
                                      {"stage": "blockwise-scale", "from": str(in_dir), **{k: report[k] for k in ("steps", "lr", "loss_first5", "loss_last5")}})
                save_state(out_dir / "layers" / f"{li:04d}.safetensors", new_st)
                reports[li] = report
                self.log(f"layer {li}: loss {report['loss_first5']:.5f} -> "
                         f"{report['loss_last5']:.5f} ({time.time()-t0:.0f}s)")
                del refined, new_st
            else:
                # pass-through layer: apply its state and forward activations
                layer = self.load_layer(li)
                self._apply_state(layer, li, tensors)
                inps = self._forward_all(layer, inps, calib_ids, ranges, li)
                del layer
                torch.cuda.empty_cache()
                _trim()
                self.log(f"layer {li}: passthrough ({time.time()-t0:.0f}s)")
            del tensors, st
            _trim()
        (out_dir / "blockwise_reports.json").write_text(json.dumps(reports, indent=2, default=str))
        return reports
