#!/usr/bin/env python3
"""Rewrite a (possibly split) GGUF without the PLE/engram tensors and
metadata, producing a single-file GGUF.

Used for (a) the engram ablation measurement (Phase 1): same weights,
PLE graph disabled by construction; and (b) prototyping the converter
option that omits PLE when exporting our ternary model.

Drops:
  - tensor `per_layer_token_embd.weight` (and any --drop-tensor given)
  - KV keys matching `ple` (e.g. `<arch>.ple.*` hparams)
  - split bookkeeping keys (`general.split.no/count`), since the
    output is a single file.

Everything else (tokenizer, chat template, all other tensors/KVs) is
copied verbatim via gguf-py from the llama.cpp clone in third_party/.

Usage:
  python3 scripts/strip_ple_gguf.py OUT.gguf IN-00001.gguf IN-00002.gguf ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "llama.cpp" / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output")
    ap.add_argument("inputs", nargs="+", help="GGUF shard(s), in split order")
    ap.add_argument("--drop-tensor", action="append", default=[],
                    help="extra tensor name to drop (repeatable)")
    ap.add_argument("--keep-ple", action="store_true",
                    help="keep PLE tensor/KVs (only merges splits)")
    args = ap.parse_args()

    drop_tensors = set(args.drop_tensor)
    if not args.keep_ple:
        drop_tensors.add("per_layer_token_embd.weight")

    def drop_tensor(name: str) -> bool:
        if name in drop_tensors:
            return True
        # blk.<i>.ple_* projections (key/value/conv/norms) only exist for the
        # PLE layer; without ple.* metadata the loader never creates them.
        return not args.keep_ple and ".ple_" in name

    first = GGUFReader(args.inputs[0])
    arch_field = first.fields.get("general.architecture")
    arch = str(arch_field.contents()) if arch_field is not None else None
    del first
    writer = GGUFWriter(args.output, arch=arch, use_temp_file=False)
    seen_kv: set[str] = set()
    written: list[str] = []
    dropped_tensors: list[str] = []
    dropped_kv: list[str] = []

    for path in args.inputs:
        reader = GGUFReader(path)
        for key, field in reader.fields.items():
            if key in seen_kv:
                continue
            seen_kv.add(key)
            lk = key.lower()
            if lk in ("split.no", "split.count", "split.tensors.count",
                      "general.split.no", "general.split.count"):
                dropped_kv.append(key)
                continue
            if not args.keep_ple and "ple" in lk:
                dropped_kv.append(key)
                continue
            vtype = field.types[0]
            sub = field.types[1] if len(field.types) > 1 else None
            writer.add_key_value(key, field.contents(), vtype, sub)
        for tensor in reader.tensors:
            if drop_tensor(tensor.name):
                dropped_tensors.append(tensor.name)
                continue
            writer.add_tensor(tensor.name, tensor.data)
            written.append(tensor.name)
        del reader

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"wrote {args.output}")
    print(f"  tensors kept: {len(written)}")
    print(f"  tensors dropped: {dropped_tensors}")
    print(f"  kv dropped: {dropped_kv}")


if __name__ == "__main__":
    main()
