"""PLE (n-gram embedding) embedding precomputation for calibration.

The full n-gram table is 20.48B values (BF16 = 41 GB, spread over 128
checkpoint shards of [1250028, 128]). It can never be materialized on
this machine (39 GiB RAM, 12 GB VRAM). For GPTQ calibration we need,
per calibration token, the 2048-dim concatenated n-gram embedding
(`Qwen4MoeTextNGramEmbedding.forward` output, before key/value proj).
That is computed once, streaming each shard a single time:

1. Replicate the hash -> row-id computation exactly (same algorithm as
   transformers' `Qwen4MoeTextNGramEmbedding`, Apache-2.0: EOS-segment
   aware shifting, splitmix layer multipliers, per-head prime vocab
   sizes/offsets). Validated against the transformers module in tests.
2. Group all (token, head) row ids by shard, load each shard once,
   gather its rows into the output array [n_tokens, n_heads, 128].

The resulting embeddings feed the PLE layer math in squishml.ple_layer
(during layer-1 capture the gated value/conv uses the live hidden
states, so only the static embedding part is precomputed).
"""
from __future__ import annotations

import math

import torch


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_MASK64 = (1 << 64) - 1
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB


def build_layer_multipliers(unigram_vocab_size: int, ngram_size: int,
                            ple_layer_index: int, seed: int) -> torch.Tensor:
    """Same construction as transformers' _build_layer_multipliers."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def head_tables(config) -> tuple[list[int], list[int]]:
    """(head_vocab_sizes, head_offsets) for ngram_heads of this config."""
    ngram_heads = (config.ngram_size - 1) * config.heads_per_ngram
    sizes, offsets, total = [], [], 0
    for head_idx in range(ngram_heads):
        size = _find_nth_prime_after(config.ngram_vocab_size_base - 1, head_idx + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    return sizes, offsets


def _shift_right_ignore_eos(token_ids: torch.Tensor, shift: int, eos_token_id: int) -> torch.Tensor:
    if shift == 0:
        return token_ids
    batch_size, seq_len = token_ids.shape
    positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
    eos_positions = torch.where(token_ids == eos_token_id, positions, -1)
    previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
    previous_eos = torch.cat(
        [eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
    segment_start = previous_eos + 1
    position_in_segment = positions.unsqueeze(0) - segment_start
    source_positions = positions - shift
    gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
    shifted = token_ids.gather(dim=1, index=gather_positions)
    valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, token_ids.new_full((), eos_token_id))


def ngram_row_ids(input_ids: torch.Tensor, config, ple_layer_index: int = 0,
                  device=None) -> torch.Tensor:
    """Row ids into the n-gram table: [B, S, ngram_heads] (long).

    Replicates Qwen4MoeTextNGramEmbedding.forward with cache=None
    (previous context = EOS padding), without the embedding lookup.
    """
    eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    ngram_size = config.ngram_size
    heads_per_ngram = config.heads_per_ngram
    input_ids = input_ids.long()
    if device is not None:
        input_ids = input_ids.to(device)
    context_len = ngram_size - 1
    previous_context = input_ids.new_full((input_ids.shape[0], context_len), eos)
    token_history = torch.cat([previous_context, input_ids], dim=-1)
    shifted = [_shift_right_ignore_eos(token_history, s, eos) for s in range(ngram_size)]
    multipliers = build_layer_multipliers(
        config.vocab_size, ngram_size, ple_layer_index, config.seed).to(input_ids.device)
    sizes, offsets = head_tables(config)
    sizes_t = torch.tensor(sizes, dtype=torch.long, device=input_ids.device)
    offsets_t = torch.tensor(offsets, dtype=torch.long, device=input_ids.device)
    blocks = []
    for ngram in range(2, ngram_size + 1):
        start = (ngram - 2) * heads_per_ngram
        end = start + heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for pos in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[pos] * multipliers[pos])
        ids = torch.remainder(mixed.unsqueeze(-1), sizes_t[start:end].view(1, 1, -1))
        blocks.append(ids + offsets_t[start:end].view(1, 1, -1))
    row_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1]:]
    return row_ids


def gather_embeddings(row_ids: torch.Tensor, shard_loader, rows_per_shard: int,
                      device) -> torch.Tensor:
    """Gather table rows for all row ids, streaming shards one at a time.

    row_ids: [N, H] long (any device; moved to CPU for grouping).
    shard_loader(shard_idx) -> Tensor [rows_per_shard, D] (callable once per shard).
    Returns float tensor [N, H*D] on `device` (bf16 in, kept bf16).
    """
    ids = row_ids.detach().cpu()
    n_heads_total = ids.shape[-1]
    flat = ids.reshape(-1)
    shard_idx = flat // rows_per_shard
    row_in_shard = flat % rows_per_shard
    order = torch.argsort(shard_idx, stable=True)
    sorted_shard = shard_idx[order]
    n_shards = int(shard_idx.max()) + 1
    bounds = torch.searchsorted(sorted_shard, torch.arange(n_shards + 1))
    gathered = None
    for s in range(n_shards):
        lo, hi = int(bounds[s]), int(bounds[s + 1])
        if lo >= hi:
            continue
        table = shard_loader(s)  # CPU tensor [rows_per_shard, D]
        if gathered is None:
            gathered = torch.empty((flat.shape[0], table.shape[1]), dtype=table.dtype)
        sel = order[lo:hi]
        gathered[sel] = table[row_in_shard[sel]]
        del table
    return gathered.view(*ids.shape[:-1], n_heads_total * gathered.shape[1]).to(device)
