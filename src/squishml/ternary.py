"""Ternary quantization prototype (numpy only).

Implements the Bonsai/PTQ1_0 arithmetic described in docs/RESEARCH.md:

- Blockwise Hadamard rotation with a shared +-1 sign vector per input
  width. Stored (rotated) weight ``Q ~= W @ R`` with ``R = S @ H``
  (S = diag(signs), H = block-diagonal normalized Sylvester Hadamard).
  Runtime computes ``y = Q @ (H @ (signs * x))``; the equivalent
  original-basis weight is ``Q @ H @ S``.
- Per-group ternary rounding to codes in {-1, 0, +1} with one FP16
  scale per (row, group of 128). RTN (round-to-nearest with a
  least-squares threshold/scale search) only -- GPTQ is Phase 2
  (needs torch + calibration Hessians), see TASKS.md.
- PTQ1_0 block codec: 28 bytes per 128 weights (ggml type 143),
  base-3 digit packing, FP16 scale. Byte layout per the format spec
  in OpenBonsai's docs/formats.md (checked against Prism's
  ggml-quants.c); decode inverts the encoder's byte map by enumeration
  (the map q -> ceil(q*256/243) for q in [0,242] is injective, which
  the tests assert), so no LUT tricks are needed here.

This module is deliberately dependency-light (numpy) so the codec and
rotation can be tested on any machine. It is a prototype for the real
pipeline, not an optimized kernel.
"""
from __future__ import annotations

import numpy as np

GROUP = 128
PTQ1_0_BLOCK_BYTES = 28
PTQ1_0_BYTES_PER_WEIGHT = PTQ1_0_BLOCK_BYTES / GROUP  # 1.75 bits/weight


# ---------------------------------------------------------------- rotation

def hadamard_matrix(n: int) -> np.ndarray:
    """Normalized Sylvester Hadamard matrix of size n (power of two)."""
    if n < 1 or (n & (n - 1)):
        raise ValueError(f"Hadamard size must be a power of two, got {n}")
    if n == 1:
        return np.ones((1, 1), dtype=np.float64)
    h = hadamard_matrix(n // 2)
    top = np.concatenate([h, h], axis=1)
    bottom = np.concatenate([h, -h], axis=1)
    return np.concatenate([top, bottom], axis=0) / np.sqrt(2.0)


def _apply_block_hadamard(x: np.ndarray, block: int) -> np.ndarray:
    """Apply block-diagonal H along the last axis: x [..., :] -> [..., :] with
    each consecutive block of `block` entries multiplied by H_block."""
    if x.shape[-1] % block:
        raise ValueError(f"last dim {x.shape[-1]} not divisible by block {block}")
    h = hadamard_matrix(block)
    shape = x.shape
    y = x.reshape(-1, block) @ h.T  # H is symmetric; @ h.T == @ h
    return y.reshape(shape)


def rotate_weights(w: np.ndarray, signs: np.ndarray, block: int) -> np.ndarray:
    """W -> W @ R = ((W * signs) @ H)  (row-wise). w: [rows, in], signs: [in] +-1."""
    w = np.asarray(w, dtype=np.float64)
    signs = np.asarray(signs, dtype=np.float64)
    if w.shape[-1] != signs.shape[0]:
        raise ValueError(f"signs width {signs.shape[0]} != weight width {w.shape[-1]}")
    return _apply_block_hadamard(w * signs, block)


def unrotate_weights(q: np.ndarray, signs: np.ndarray, block: int) -> np.ndarray:
    """Q -> Q @ R^T = ((Q @ H) * signs): equivalent original-basis weight."""
    q = np.asarray(q, dtype=np.float64)
    signs = np.asarray(signs, dtype=np.float64)
    return _apply_block_hadamard(q, block) * signs


def rotate_activation(x: np.ndarray, signs: np.ndarray, block: int) -> np.ndarray:
    """Runtime side: x -> H @ (signs * x) along the last axis."""
    x = np.asarray(x, dtype=np.float64)
    signs = np.asarray(signs, dtype=np.float64)
    return _apply_block_hadamard(x * signs, block)


def seeded_signs(width: int, seed: int) -> np.ndarray:
    """Deterministic +-1 sign vector (matches the *idea* of Prism-layout
    signs: one vector per width, stored in the file; any vector works)."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=width)


# ---------------------------------------------------------------- ternary RTN

def ternary_rtn(w_rot: np.ndarray, group: int = GROUP,
                ratios: np.ndarray | None = None):
    """Round-to-nearest ternary per (row, group) with least-squares
    threshold/scale search (the RTN baseline GPTQ must beat).

    For each group: candidates delta = r * mean|w|, r in ratios;
    alpha = mean(|w| : |w| > delta); code = sign(w) if |w| > delta else 0.
    Picks the candidate minimizing squared error vs the rotated weights.

    Returns (codes int8 [rows, cols], scales fp16 [rows, cols/group]).
    """
    w = np.asarray(w_rot, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] % group:
        raise ValueError(f"need [rows, k*{group}], got {w.shape}")
    if ratios is None:
        ratios = np.arange(0.30, 1.201, 0.05)
    rows, cols = w.shape
    ng = cols // group
    wg = w.reshape(rows, ng, group)
    abs_w = np.abs(wg)
    mean_abs = abs_w.mean(axis=2, keepdims=True)

    best_err = np.full((rows, ng), np.inf)
    best_codes = np.zeros((rows, ng, group), dtype=np.int8)
    best_scale = np.zeros((rows, ng), dtype=np.float64)
    for r in ratios:
        delta = r * mean_abs
        mask = abs_w > delta
        cnt = mask.sum(axis=2)
        alpha = np.where(cnt > 0, (abs_w * mask).sum(axis=2) / np.maximum(cnt, 1), 0.0)
        codes = np.where(mask, np.sign(wg), 0.0)
        err = ((codes * alpha[:, :, None] - wg) ** 2).sum(axis=2)
        better = err < best_err
        if better.any():
            best_err = np.where(better, err, best_err)
            best_codes = np.where(better[:, :, None], codes.astype(np.int8), best_codes)
            best_scale = np.where(better, alpha, best_scale)
    return best_codes.reshape(rows, cols), best_scale.astype(np.float16)


def dequantize(codes: np.ndarray, scales: np.ndarray, group: int = GROUP) -> np.ndarray:
    """codes [rows, cols] x scales [rows, cols/group] -> float64 [rows, cols]
    in the *rotated* basis."""
    codes = np.asarray(codes)
    rows, cols = codes.shape
    ng = cols // group
    s = np.asarray(scales, dtype=np.float64)
    if s.shape != (rows, ng):
        raise ValueError(f"scales shape {s.shape} != {(rows, ng)}")
    return (codes.reshape(rows, ng, group).astype(np.float64) * s[:, :, None]).reshape(rows, cols)


def quantize_rtn(w: np.ndarray, signs: np.ndarray, block: int, group: int = GROUP):
    """Full RTN path: rotate -> ternary round. Returns (codes, scales) such
    that unrotate_weights(dequantize(codes, scales), signs, block) ~= w."""
    return ternary_rtn(rotate_weights(w, signs, block), group=group)


def dense_weight(codes: np.ndarray, scales: np.ndarray, signs: np.ndarray,
                 block: int, group: int = GROUP) -> np.ndarray:
    """Equivalent original-basis dense weight from ternary codes/scales."""
    return unrotate_weights(dequantize(codes, scales, group=group), signs, block)


# ---------------------------------------------------------------- PTQ1_0 codec

# byte -> base-3 value q, by enumerating the encoder map ceil(q*256/243).
def _build_decode_map() -> dict[int, int]:
    m = {}
    for q in range(243):
        b = -(-q * 256 // 243)  # ceil
        assert b not in m, f"encoder byte map not injective at q={q}"
        m[b] = q
    return m


_BYTE_TO_Q = _build_decode_map()


def _canonicalize(codes: np.ndarray, scales: np.ndarray):
    """Canonical (codes, scales) copies: negative scale -> negate codes and
    take abs; zero scale -> zero codes. Same decoded function."""
    codes = np.array(codes, dtype=np.int8, copy=True)
    scales = np.array(scales, dtype=np.float16, copy=True)
    rows, cols = codes.shape
    ng = cols // GROUP
    cv = codes.reshape(rows, ng, GROUP)
    sf = scales.astype(np.float64)
    neg = sf < 0
    if neg.any():
        cv[neg] = -cv[neg]
        scales = np.abs(scales)
        sf = np.abs(sf)
    dead = sf == 0
    if dead.any():
        cv[dead] = 0
    return codes, scales


def _check_codes(codes: np.ndarray) -> None:
    if codes.size and (codes.min() < -1 or codes.max() > 1):
        raise ValueError("PTQ1_0 codes must be in {-1, 0, +1}")
    if not np.isfinite(np.asarray(codes, dtype=np.float64)).all():
        raise ValueError("codes must be finite")


def pack_ptq1_0(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """codes int8 [rows, cols] (cols % 128 == 0), scales fp16 [rows, cols/128]
    -> uint8 [rows, (cols/128)*28]."""
    codes = np.asarray(codes)
    scales = np.asarray(scales)
    if codes.ndim != 2 or codes.shape[1] % GROUP:
        raise ValueError(f"codes must be [rows, k*{GROUP}], got {codes.shape}")
    rows, cols = codes.shape
    if scales.shape != (rows, cols // GROUP):
        raise ValueError(f"scales must be {(rows, cols // GROUP)}, got {scales.shape}")
    _check_codes(codes)
    if not np.isfinite(scales.astype(np.float64)).all():
        raise ValueError("scales must be finite")
    codes, scales = _canonicalize(codes, scales)
    ng = cols // GROUP
    d = (codes.reshape(rows * ng, GROUP).astype(np.int64) + 1)  # digits 0..2
    out = np.empty((rows * ng, PTQ1_0_BLOCK_BYTES), dtype=np.uint8)

    def enc(q: np.ndarray) -> np.ndarray:
        return ((q * 256 + 242) // 243).astype(np.uint8)  # ceil(q*256/243)

    # qs[m], m<16: weights m + 16n, n=0..4  -> digit weights 81,27,9,3,1 by n
    q = (81 * d[:, 0:16] + 27 * d[:, 16:32] + 9 * d[:, 32:48]
         + 3 * d[:, 48:64] + d[:, 64:80])
    out[:, 0:16] = enc(q)
    # qs[16+m], m<8: weights 80 + m + 8n, n=0..4
    q = (81 * d[:, 80:88] + 27 * d[:, 88:96] + 9 * d[:, 96:104]
         + 3 * d[:, 104:112] + d[:, 112:120])
    out[:, 16:24] = enc(q)
    # qh[h], h<2: weights 120 + h + 2n, n=0..3, q *= 3 (digits fill top 4)
    q = (27 * d[:, 120:122] + 9 * d[:, 122:124] + 3 * d[:, 124:126]
         + d[:, 126:128]) * 3
    out[:, 24:26] = enc(q)
    out[:, 26:28] = np.ascontiguousarray(scales, dtype="<f2").reshape(rows * ng, 1).view(np.uint8)
    return out.reshape(rows, ng * PTQ1_0_BLOCK_BYTES)


def unpack_ptq1_0(blocks: np.ndarray):
    """uint8 [rows, ng*28] -> (codes int8 [rows, ng*128], scales fp16 [rows, ng])."""
    blocks = np.asarray(blocks, dtype=np.uint8)
    if blocks.ndim == 1:
        blocks = blocks.reshape(1, -1)
    rows, total = blocks.shape
    if total % PTQ1_0_BLOCK_BYTES:
        raise ValueError(f"row bytes {total} not a multiple of {PTQ1_0_BLOCK_BYTES}")
    ng = total // PTQ1_0_BLOCK_BYTES
    b = blocks.reshape(rows * ng, PTQ1_0_BLOCK_BYTES)
    digits = np.empty((rows * ng, GROUP), dtype=np.int64)
    scales = np.ascontiguousarray(b[:, 26:28]).view("<f2").reshape(rows, ng).astype(np.float16)

    def to_digits(byte_col: np.ndarray, n_digits: int) -> np.ndarray:
        """bytes -> base-3 digits, most significant first, last digit dropped
        when n_digits == 4 packed into a 5-digit q (qh case)."""
        q = np.array([_BYTE_TO_Q.get(int(x), -1) for x in byte_col.ravel()], dtype=np.int64)
        q = q.reshape(byte_col.shape)
        if q.min() < 0:
            raise ValueError("byte not producible by the PTQ1_0 encoder map")
        out = np.empty(byte_col.shape + (n_digits,), dtype=np.int64)
        qq = q.copy()
        full = np.empty(byte_col.shape + (5,), dtype=np.int64)
        for i in range(4, -1, -1):
            full[:, :, i] = qq % 3
            qq //= 3
        return full[:, :, 5 - n_digits:] if n_digits < 5 else full

    # qs[0:16]: digit n (n=0..4) is weight m + 16n
    seg = to_digits(b[:, 0:16], 5)          # [nb, 16, 5]
    for n in range(5):
        digits[:, n * 16:(n + 1) * 16] = seg[:, :, n]
    # qs[16:24]: digit n is weight 80 + m + 8n
    seg = to_digits(b[:, 16:24], 5)         # [nb, 8, 5]
    for n in range(5):
        digits[:, 80 + n * 8:80 + (n + 1) * 8] = seg[:, :, n]
    # qh[0:2]: 4 digits (q was *3, so base-3 has trailing 0), digit n is
    # weight 120 + h + 2n
    seg = to_digits(b[:, 24:26], 5)         # [nb, 2, 5], last digit always 0
    if (seg[:, :, 4] != 0).any():
        raise ValueError("qh byte does not decode to a multiple of 3")
    for n in range(4):
        digits[:, 120 + n * 2:120 + n * 2 + 2] = seg[:, :, n]
    codes = (digits - 1).astype(np.int8).reshape(rows, ng * GROUP)
    return codes, scales


def ptq1_0_nbytes(rows: int, cols: int) -> int:
    if cols % GROUP:
        raise ValueError(f"cols {cols} must be a multiple of {GROUP}")
    return rows * (cols // GROUP) * PTQ1_0_BLOCK_BYTES
