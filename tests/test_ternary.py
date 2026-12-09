"""Tests for src/squishml/ternary.py. Runnable with or without pytest:
    python3 tests/test_ternary.py     (plain)
    python3 -m pytest tests -q        (if pytest installed)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from squishml.ternary import (
    GROUP,
    dense_weight,
    dequantize,
    hadamard_matrix,
    pack_ptq1_0,
    ptq1_0_nbytes,
    quantize_rtn,
    rotate_activation,
    rotate_weights,
    seeded_signs,
    ternary_rtn,
    unpack_ptq1_0,
    unrotate_weights,
)


def test_hadamard_orthogonal():
    for n in (1, 2, 4, 128, 4096):
        h = hadamard_matrix(n)
        assert np.allclose(h @ h.T, np.eye(n), atol=1e-10), n


def test_rotation_roundtrip_and_function():
    rng = np.random.default_rng(0)
    block, width = 128, 512
    w = rng.normal(size=(17, width))
    x = rng.normal(size=(9, width))  # one activation row per token
    signs = seeded_signs(width, seed=width).astype(np.float64)
    w_rot = rotate_weights(w, signs, block)
    # unrotate(rotate(W)) == W
    assert np.allclose(unrotate_weights(w_rot, signs, block), w, atol=1e-9)
    # runtime identity: (W R) @ (R^T x) == W x, with R^T x = H (s * x)
    y_stored = rotate_activation(x, signs, block) @ w_rot.T
    assert np.allclose(y_stored, x @ w.T, atol=1e-8)


def test_ternary_rtn_shape_and_range():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(33, 1024)) * rng.lognormal(size=(33, 1))
    codes, scales = ternary_rtn(w)
    assert codes.shape == (33, 1024) and codes.dtype == np.int8
    assert set(np.unique(codes).tolist()) <= {-1, 0, 1}
    assert scales.shape == (33, 1024 // GROUP) and scales.dtype == np.float16
    assert (scales >= 0).all()
    deq = dequantize(codes, scales)
    # RTN ternary should be much closer than all-zero, and zeros are common
    err = np.linalg.norm(deq - w) / np.linalg.norm(w)
    assert 0.2 < err < 0.9, err
    assert 0.1 < (codes == 0).mean() < 0.7


def test_ptq1_0_roundtrip_random():
    rng = np.random.default_rng(2)
    for rows, cols in ((1, 128), (5, 256), (64, 4096)):
        codes = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(rows, cols))
        scales = np.abs(rng.normal(size=(rows, cols // GROUP))).astype(np.float16)
        packed = pack_ptq1_0(codes, scales)
        assert packed.dtype == np.uint8
        assert packed.shape == (rows, ptq1_0_nbytes(rows, cols) // rows)
        back_codes, back_scales = unpack_ptq1_0(packed)
        assert np.array_equal(back_codes, codes), (rows, cols)
        assert np.array_equal(back_scales, scales), (rows, cols)


def test_ptq1_0_canonicalization():
    # negative scale == negated codes with positive scale (same function)
    codes = np.array([[1, -1, 0, 1] * 32], dtype=np.int8)
    s_pos = np.array([[0.5]], dtype=np.float16)
    s_neg = np.array([[-0.5]], dtype=np.float16)
    assert np.array_equal(pack_ptq1_0(codes, s_pos), pack_ptq1_0(-codes, s_neg))
    # zero scale zeroes codes
    back, bs = unpack_ptq1_0(pack_ptq1_0(codes, np.array([[0.0]], dtype=np.float16)))
    assert (back == 0).all() and (bs == 0).all()


def test_ptq1_0_all_zero_group():
    codes = np.zeros((3, 256), dtype=np.int8)
    scales = np.full((3, 2), 1.25, dtype=np.float16)
    packed = pack_ptq1_0(codes, scales)
    back, back_s = unpack_ptq1_0(packed)
    assert (back == 0).all()
    assert np.array_equal(back_s, scales)


def test_full_rtn_pipeline_beats_naive():
    rng = np.random.default_rng(3)
    width, block = 2048, 512
    # heavy-tailed rows: a few large weights among many small (rotation's target)
    w = rng.normal(size=(64, width))
    w[:, ::37] *= 6.0
    signs = seeded_signs(width, seed=width)
    codes, scales = quantize_rtn(w, signs, block)
    wq = dense_weight(codes, scales, signs, block)
    err_rot = np.linalg.norm(wq - w) / np.linalg.norm(w)
    # no-rotation baseline: signs all +1, block 1 (identity rotation)
    codes0, scales0 = quantize_rtn(w, np.ones(width, dtype=np.int8), 1)
    wq0 = dense_weight(codes0, scales0, np.ones(width, dtype=np.int8), 1)
    err_plain = np.linalg.norm(wq0 - w) / np.linalg.norm(w)
    assert err_rot < err_plain, (err_rot, err_plain)


def test_ptq1_0_rejects_bad_inputs():
    for bad_codes, bad_scales in (
        (np.full((1, 128), 2, dtype=np.int8), np.ones((1, 1), dtype=np.float16)),
        (np.zeros((1, 100), dtype=np.int8), np.ones((1, 1), dtype=np.float16)),
        (np.zeros((1, 128), dtype=np.int8), np.ones((1, 2), dtype=np.float16)),
    ):
        try:
            pack_ptq1_0(bad_codes, bad_scales)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_pack_matches_openbonsai_codec_if_present():
    """Cross-check byte-for-byte against OpenBonsai's PTQ1_0 codec when the
    research clone is present (third_party/). This pins our independent
    implementation to the format Prism's runtime decodes."""
    ob = Path(__file__).resolve().parent.parent / "third_party" / "openbonsai"
    if not (ob / "openbonsai" / "formats" / "ptq1_0.py").exists():
        print("SKIP openbonsai cross-check (clone absent)")
        return
    sys.path.insert(0, str(ob))
    import openbonsai.formats.ptq1_0 as ob_ptq  # noqa: E402

    rng = np.random.default_rng(4)
    codes = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(11, 384))
    scales = np.abs(rng.normal(size=(11, 3))).astype(np.float16)
    ours = pack_ptq1_0(codes, scales)
    theirs = ob_ptq.encode(codes, scales)
    assert np.array_equal(ours, theirs), "byte mismatch vs OpenBonsai codec"
    # and their decoder reads our bytes back to the same codes/scales
    tc, ts = ob_ptq.decode(ours)
    assert np.array_equal(tc, codes) and np.array_equal(ts, scales)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
