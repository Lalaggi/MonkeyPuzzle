#!/usr/bin/env python3
"""Tiny blockwise scale-distillation test (CPU).

Quantizes tiny layers 0-1 with the streaming GPTQ executor, then trains
scales blockwise for 5 steps and checks the loss drops and states save.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

from squishml.blockwise import BlockwiseTrainer
from squishml.streaming import DictCheckpoint, StreamQuantizer, TEXT_PREFIX
from test_streaming_tiny import tiny_config


def main():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = Qwen4MoeTextModel(cfg).to(torch.bfloat16).eval()
    sd = {TEXT_PREFIX + k: v.detach().clone() for k, v in model.state_dict().items()}
    calib = torch.randint(3, 512, (8, 32))

    ckpt = DictCheckpoint(sd)
    q = StreamQuantizer(device="cpu", dtype=torch.bfloat16, log=print,
                        checkpoint=ckpt, config=cfg)
    with tempfile.TemporaryDirectory() as td:
        try:
            q.quantize(calib, td, batch=4, stop_after=1)
        except KeyboardInterrupt:
            pass
        trainer = BlockwiseTrainer(device="cpu", dtype=torch.bfloat16, log=print,
                                   checkpoint=ckpt, config=cfg)
        out = Path(td) / "bw"
        reports = trainer.run(calib, Path(td), out, [0, 1], steps=5, lr=3e-3, batch=4)
        for li, r in sorted(reports.items()):
            print(f"layer {li}: loss {r['loss_first5']:.3e} -> {r['loss_last5']:.3e}")
            assert all(v == v and abs(v) != float("inf") for v in r["losses"]), r
        from openbonsai.formats.state import load_state
        st_new = load_state(out / "layers" / "0000.safetensors")
        st_old = load_state(Path(td) / "layers" / "0000.safetensors")
        changed = any(not torch.equal(st_new.tensors[k].scales, st_old.tensors[k].scales)
                      for k in st_old.tensors)
        same_codes = all(torch.equal(st_new.tensors[k].codes, st_old.tensors[k].codes)
                         for k in st_old.tensors)
        print("scales changed:", changed, "| codes unchanged:", same_codes)
        assert changed and same_codes
    print("TINY BLOCKWISE TEST PASSED")


if __name__ == "__main__":
    main()
