#!/usr/bin/env python3
"""Router top-k overlap diagnostic: BF16-prefix vs quantized-prefix routing.

Dual streaming pass over a calibration subset: maintain BF16 activations
and quantized (v3-state) activations side by side, layer by layer. At each
layer capture the router input for both streams (pre-hook on mlp.gate),
compute top-k indices with the (identical, precise) router weights, and
report overlap. Also reports overlap when both streams use the *same*
quantized inputs but router weights... (router weights are identical by
construction in our exports, so input drift is the only source.)

Usage: .venv/bin/python scripts/router_overlap.py [--blocks 32] [--batch 4]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from openbonsai.formats.state import load_state
from squishml.streaming import StreamQuantizer


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__code__ if False else __doc__)
    ap.add_argument("--calib", default=str(ROOT / "data/calib_v2.npy"))
    ap.add_argument("--state-dir", default=str(ROOT / "runs/monkeypuzzle-v3"))
    ap.add_argument("--checkpoint", default=str(ROOT / "models/hf/Qwen4-35B-A3B"))
    ap.add_argument("--blocks", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    calib = torch.from_numpy(np.load(args.calib).astype(np.int64))[: args.blocks]
    q = StreamQuantizer(args.checkpoint, device="cuda", dtype=torch.bfloat16)
    ranges = [(i, min(i + args.batch, len(calib))) for i in range(0, len(calib), args.batch)]
    hc = q.hc
    embed = q.load_embed()
    bf = torch.empty(len(calib), calib.shape[1], hc * q.hidden, dtype=torch.bfloat16)
    qz = torch.empty_like(bf)
    for lo, hi in ranges:
        e = embed[calib[lo:hi].to(q.device)].repeat(1, 1, hc).cpu()
        bf[lo:hi] = e
        qz[lo:hi] = e
    del embed
    if q.ple_layer is not None:
        q.precompute_ple_embeddings(calib)

    print(f"{'layer':>6} {'overlap':>8} {'logit_cos':>9} {'act_relerr':>10}")
    overlaps = []
    for li in range(q.n_layers):
        teacher = q.load_layer(li)
        t_cur = q._ple_current if li == q.ple_layer else None
        student = q.load_layer(li)
        s_cur = q._ple_current if li == q.ple_layer else None
        st = load_state(Path(args.state_dir) / "layers" / f"{li:04d}.safetensors")
        q._apply_state(student, li, st.tensors)
        del st

        def router_logits(layer, x, ids, lo, hi, cur):
            if cur is not None:
                cur.current = q._ple_emb[lo:hi].to(q.device)
            captured = {}
            def hook(mod, args_):
                captured["x"] = args_[0].detach()
            h = layer.mlp.gate.register_forward_pre_hook(hook)
            try:
                q.layer_forward(layer, x, ids)
            finally:
                h.remove()
            return layer.mlp.gate(captured["x"].reshape(-1, captured["x"].shape[-1]))[0]

        inter = 0
        total = 0
        cos_sum = 0.0
        bf_next = torch.empty_like(bf)
        qz_next = torch.empty_like(qz)
        for lo, hi in ranges:
            ids = calib[lo:hi]
            lt = router_logits(teacher, bf[lo:hi].to(q.device), ids, lo, hi, t_cur)
            ls = router_logits(student, qz[lo:hi].to(q.device), ids, lo, hi, s_cur)
            kt = torch.topk(lt.float(), q.tc.num_experts_per_tok, dim=-1).indices
            ks = torch.topk(ls.float(), q.tc.num_experts_per_tok, dim=-1).indices
            # overlap per token
            for a, b in zip(kt, ks):
                inter += len(set(a.tolist()) & set(b.tolist()))
                total += a.numel()
            cos_sum += torch.nn.functional.cosine_similarity(
                lt.float(), ls.float(), dim=-1).mean().item()
            if li == q.ple_layer:
                t_cur.current = q._ple_emb[lo:hi].to(q.device)
            bf_next[lo:hi] = q.layer_forward(teacher, bf[lo:hi].to(q.device), ids).cpu()
            if li == q.ple_layer:
                s_cur.current = q._ple_emb[lo:hi].to(q.device)
            qz_next[lo:hi] = q.layer_forward(student, qz[lo:hi].to(q.device), ids).cpu()
        overlap = inter / max(total, 1)
        overlaps.append(overlap)
        relerr = ((qz_next.float() - bf_next.float()).norm() / bf_next.float().norm()).item()
        print(f"{li:6d} {overlap:8.4f} {cos_sum/len(ranges):9.4f} {relerr:10.4f}", flush=True)
        bf, qz = bf_next, qz_next
        del teacher, student
        torch.cuda.empty_cache()
    print(f"mean overlap {np.mean(overlaps):.4f} min {np.min(overlaps):.4f} "
          f"at layer {int(np.argmin(overlaps))}")


if __name__ == "__main__":
    main()
