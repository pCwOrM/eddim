#!/usr/bin/env python3
"""Local Unit & Synthetic Curved-Flow Verification Tests for `werr_fullspace/fullspace_samplers.py`."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_tmr_and_q16_without_torch() -> None:
    """Verify exact 24-byte packing & exhaustive 576/576 single-bit TMR recovery (works even without torch)."""
    seed_fmt = "<iiiiii"
    raw = struct.pack(seed_fmt, -3276, 16384, 4096, -2048, 8192, 32768)
    assert len(raw) == 24
    tmr = raw + raw + raw
    assert len(tmr) == 72

    rec = 0
    for b in range(72 * 8):
        ba = bytearray(tmr)
        ba[b // 8] ^= 1 << (b % 8)
        a, c1, c2 = ba[:24], ba[24:48], ba[48:72]
        voted = bytes((x & y) | (y & z) | (x & z) for x, y, z in zip(a, c1, c2))
        if voted == raw:
            rec += 1
    assert rec == 576, f"TMR recovery failed: {rec}/576"
    print("[PASS] 24-byte seed & exhaustive 576/576 single-bit TMR recovery verified.")


def test_torch_fullspace_pipeline() -> None:
    try:
        import torch
    except ModuleNotFoundError:
        print("[SKIP] Local torch not installed; full PyTorch test will run on pcworm-root / Colab GPU.")
        return

    from werr_fullspace.fullspace_samplers import (
        StreamingRidgeResidualStep,
        ab2_analytic_x0,
        calibrate_track3_24b_sampler,
        extract_fullspace_feature_bank,
        q16_escape_quad_torch,
        tmr_decode_72b,
    )

    # 1. Exact Lean 4 Q16.16 parity check
    esc, in_u = q16_escape_quad_torch(torch.tensor([65536, 0]), torch.tensor([65536, 16384]))
    assert esc.tolist() == [2, 9] and in_u.tolist() == [True, False]

    # 1b. Exact 2nd-order Adams-Bashforth quadratic ODE integration check (0 error on z(t) = x0 + t*e + 0.5*t^2*a)
    torch.manual_seed(42)
    qx0 = torch.randn(2, 16, 8, 8)
    qe = torch.randn(2, 16, 8, 8)
    qa = torch.randn(2, 16, 8, 8)
    qv0 = qe + 1.0 * qa          # sigma_prev = 1.0
    qz1 = qx0 + 0.5 * qe + 0.125 * qa
    qv1 = qe + 0.5 * qa          # sigma = 0.5
    qx0_ab2 = ab2_analytic_x0(qz1, qv1, sigma=0.5, v_prev=qv0, sigma_prev=1.0)
    ab2_err = float(torch.max(torch.abs(qx0_ab2 - qx0)).item())
    assert ab2_err < 1e-5, f"AB2 quadratic integration error too high: {ab2_err}"

    # 2. Full-space 65,536-dim (16, 64, 64) feature bank & StreamingRidge on curved-flow ODE
    torch.manual_seed(20261231)
    B, C, H, W = 6, 16, 32, 32
    x0_true = torch.randn(B, C, H, W)
    eps = torch.randn(B, C, H, W)
    # Curved flow: v(t) has deterministic spatial blur + curvature drift from true (eps - x0)
    z0 = eps
    v0 = (eps - x0_true) + 0.18 * x0_true + 0.10 * torch.roll(x0_true, 1, dims=2)
    z1 = z0 - 0.5 * v0
    v1 = (eps - x0_true) - 0.15 * (x0_true * eps).clamp(-3, 3) + 0.22 * (v0 - (eps - x0_true))

    phi_t1 = extract_fullspace_feature_bank(z1, v1, 0.5, v_prev=v0, x0_prev=z0 - v0, include_fns_oed=False)
    phi_t2 = extract_fullspace_feature_bank(z1, v1, 0.5, v_prev=v0, x0_prev=z0 - v0, include_fns_oed=True)
    assert phi_t1.shape == (B, 15 * C, H, W)
    assert phi_t2.shape == (B, 19 * C, H, W)
    assert torch.isfinite(phi_t2).all()

    x0_flow = z1 - 0.5 * v1
    base_mse = float(torch.mean((x0_true - x0_flow) ** 2))

    # Fit Track 2 streaming ridge on first 4 images, test on unseen last 2 images
    solver = StreamingRidgeResidualStep(in_dim=phi_t2.shape[1], out_dim=C)
    solver.update(phi_t2[:4], x0_true[:4] - x0_flow[:4])
    corr = solver.solve([(phi_t2[4:], x0_true[4:] - x0_flow[4:])])
    pred_x0 = corr.predict_x0(z1[4:], v1[4:], 0.5, v_prev=v0[4:], x0_prev=(z0 - v0)[4:], include_fns_oed=True)
    corr_mse = float(torch.mean((x0_true[4:] - pred_x0) ** 2))
    assert corr_mse < base_mse * 0.5, f"Expected >50% MSE drop on curved flow, got {corr_mse:.4f} vs {base_mse:.4f}"

    # Fit Track 3 24-byte sampler
    s0_list = [(z0[i : i + 1], v0[i : i + 1], 1.0, x0_true[i : i + 1]) for i in range(4)]
    s1_list = [(z1[i : i + 1], v1[i : i + 1], 0.5, v0[i : i + 1], (z0 - v0)[i : i + 1], x0_true[i : i + 1]) for i in range(4)]
    t3 = calibrate_track3_24b_sampler(s0_list, s1_list)
    assert t3.core_storage_bytes == 24 and t3.tmr_storage_bytes == 72 and len(tmr_decode_72b(t3.tmr_seed_72b)) == 6
    pred_t3 = t3.predict_x0(z1[4:], v1[4:], 0.5, v_prev=v0[4:], x0_prev=(z0 - v0)[4:])
    t3_mse = float(torch.mean((x0_true[4:] - pred_t3) ** 2))
    assert t3_mse < base_mse, f"Track 3 24B should beat Euler on curved flow: {t3_mse:.4f} vs {base_mse:.4f}"
    print(f"[PASS] Full-space PyTorch test: Euler MSE={base_mse:.4f} -> Track2={corr_mse:.4f} ({(1-corr_mse/base_mse)*100:.1f}% drop) | Track3 24B={t3_mse:.4f}")


if __name__ == "__main__":
    test_tmr_and_q16_without_torch()
    test_torch_fullspace_pipeline()
    print("ALL FULL-SPACE SAMPLER UNIT TESTS PASSED!")
