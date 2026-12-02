#!/usr/bin/env python3
"""
COLAB T4 SESSION F-FIX — Uniform Every-Step SAT Checking (F1-exact) + Spectral-Adaptive alpha_b (F4).

Two surgical, high-ROI verifications (~7 min total on Tesla T4 using our 159.5x Triton engine):

  Part F1-exact (Fixes check_every=6 vs 10 aliasing in F1):
    Runs 30 standard EPFL LUT-6 instances (6 circuits x 5 seeds) with check_every = 1 (EVERY step!):
      - Adam (lr=0.10) and NormGD (lr=0.20) for T=500, recording exact cumulative hits at BOTH
        t=120 AND t=500 from the SAME trajectory run -> mathematically guaranteed hits(500) >= hits(120)!
      - Adam (lr=0.05, T=120) and NormMomentum (lr=0.20, mu=0.70, T=120) at check_every=1.
      - Includes all 6 core policies + spectral-adaptive `reg_adapt` (alpha_b = max(0.90, alpha_b*)).

  Part F4 (First-Principles Proposition 4 Spectral-Adaptive Test on voter, bar, max):
    Proposition 4 predicts that voter_sz_all's 447 strict origin minima with alpha_b* > 0.90
    (442 with alpha_b* = 1.000) remain trapped under fixed alpha = 0.90, explaining why sq_agg
    (alpha = 1.0) beat reg_090 (5.02% vs 16.42% unsat blocks).
    We test zero-hyperparameter block-adaptive:
        alpha_b = max(0.90, alpha_b*)
    (computed purely statically from each block's forbidden set F_b, zero gradient steps!)
    against {sq_cl, sq_agg, entropic, reg_090, reg_adapt, entropic_adapt} on:
      - voter_sz_all (d=2,143, 1,142 blocks, 447 with alpha* > 0.90)
      - bar_sz_all   (d=519,   448 blocks,   0 with alpha* > 0.90)
      - max_sz_all   (d=891,   508 blocks,   0 with alpha* > 0.90)
"""
from __future__ import annotations
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import triton
import triton.language as tl

_THIS_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/tmp"
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import colab_session_c_mechanisms as sc
import colab_session_d_v3 as sd
import colab_session_e_causal as se
import colab_session_f_scale_and_opt as sf

DEVICE = sc.DEVICE
GPU_NAME = sc.GPU_NAME
BATCH = 4096
ALPHA0 = 0.90
EPFL_REPO = sc.EPFL_REPO
OUT_JSON = os.environ.get("EXP7B_OUT_JSON", "/tmp/risultati_exp7b_fix_adapt.json")

print(f"BOOT_SESSION_F_FIX | Device: {DEVICE} ({GPU_NAME}) | Triton: {triton.__version__} | OUT: {OUT_JSON}", flush=True)


def emit(event, **values):
    print(event, json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


def save_ckpt(results: dict, tag: str):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, separators=(",", ":"))
    os.replace(tmp, OUT_JSON)
    emit("CKPT_SAVED", tag=tag, path=OUT_JSON, bytes=os.path.getsize(OUT_JSON))


# ---------------------------------------------------------------------------
# 1. Per-Block Alpha Triton Kernel (supports both fixed and spectral-adaptive alpha_b)
# ---------------------------------------------------------------------------
@triton.jit
def triton_block_eval_grad_adapt_kernel(
    sigma_ptr,       # (n, B) float32
    gs_ptr,          # (n, B) float32
    blk_vars_ptr,    # (n_blk, 7) int32
    blk_k_ptr,       # (n_blk,) int32
    blk_m_ptr,       # (n_blk,) int32
    blk_off_ptr,     # (n_blk,) int32
    blk_logm_ptr,    # (n_blk,) float32
    blk_alpha_ptr,   # (n_blk,) float32  <-- per-block alpha_b!
    cl_mask_ptr,     # (total_cl,) uint8
    h2_sum_ptr,      # (B,) float32
    h2_cnt_ptr,      # (B,) float32
    B: tl.constexpr,
    BLOCK_B: tl.constexpr,
    MODE_ID: tl.constexpr,
    WANT_H2: tl.constexpr,
):
    pid_blk = tl.program_id(0)
    pid_b = tl.program_id(1)
    b_offs = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    b_mask = b_offs < B

    k_b = tl.load(blk_k_ptr + pid_blk)
    m_b = tl.load(blk_m_ptr + pid_blk)
    off = tl.load(blk_off_ptr + pid_blk)
    alpha_b = tl.load(blk_alpha_ptr + pid_blk)
    m_bf = m_b.to(tl.float32)

    vbase = pid_blk * 7
    v0 = tl.load(blk_vars_ptr + vbase + 0)
    v1 = tl.load(blk_vars_ptr + vbase + 1)
    v2 = tl.load(blk_vars_ptr + vbase + 2)
    v3 = tl.load(blk_vars_ptr + vbase + 3)
    v4 = tl.load(blk_vars_ptr + vbase + 4)
    v5 = tl.load(blk_vars_ptr + vbase + 5)
    v6 = tl.load(blk_vars_ptr + vbase + 6)

    h0 = tl.load(sigma_ptr + v0 * B + b_offs, mask=b_mask & (k_b > 0), other=0.0)
    h1 = tl.load(sigma_ptr + v1 * B + b_offs, mask=b_mask & (k_b > 1), other=0.0)
    h2 = tl.load(sigma_ptr + v2 * B + b_offs, mask=b_mask & (k_b > 2), other=0.0)
    h3 = tl.load(sigma_ptr + v3 * B + b_offs, mask=b_mask & (k_b > 3), other=0.0)
    h4 = tl.load(sigma_ptr + v4 * B + b_offs, mask=b_mask & (k_b > 4), other=0.0)
    h5 = tl.load(sigma_ptr + v5 * B + b_offs, mask=b_mask & (k_b > 5), other=0.0)
    h6 = tl.load(sigma_ptr + v6 * B + b_offs, mask=b_mask & (k_b > 6), other=0.0)

    p0 = tl.where(k_b > 0, 0.5 * (1.0 + h0), 1.0); q0 = tl.where(k_b > 0, 0.5 * (1.0 - h0), 1.0)
    p1 = tl.where(k_b > 1, 0.5 * (1.0 + h1), 1.0); q1 = tl.where(k_b > 1, 0.5 * (1.0 - h1), 1.0)
    p2 = tl.where(k_b > 2, 0.5 * (1.0 + h2), 1.0); q2 = tl.where(k_b > 2, 0.5 * (1.0 - h2), 1.0)
    p3 = tl.where(k_b > 3, 0.5 * (1.0 + h3), 1.0); q3 = tl.where(k_b > 3, 0.5 * (1.0 - h3), 1.0)
    p4 = tl.where(k_b > 4, 0.5 * (1.0 + h4), 1.0); q4 = tl.where(k_b > 4, 0.5 * (1.0 - h4), 1.0)
    p5 = tl.where(k_b > 5, 0.5 * (1.0 + h5), 1.0); q5 = tl.where(k_b > 5, 0.5 * (1.0 - h5), 1.0)
    p6 = tl.where(k_b > 6, 0.5 * (1.0 + h6), 1.0); q6 = tl.where(k_b > 6, 0.5 * (1.0 - h6), 1.0)

    S_b = tl.zeros((BLOCK_B,), dtype=tl.float32)
    K2_b = tl.zeros((BLOCK_B,), dtype=tl.float32)
    dS0 = tl.zeros((BLOCK_B,), dtype=tl.float32); dK0 = tl.zeros((BLOCK_B,), dtype=tl.float32)
    dS1 = tl.zeros((BLOCK_B,), dtype=tl.float32); dK1 = tl.zeros((BLOCK_B,), dtype=tl.float32)
    dS2 = tl.zeros((BLOCK_B,), dtype=tl.float32); dK2 = tl.zeros((BLOCK_B,), dtype=tl.float32)
    dS3 = tl.zeros((BLOCK_B,), dtype=tl.float32); dK3 = tl.zeros((BLOCK_B,), dtype=tl.float32)
    dS4 = tl.zeros((BLOCK_B,), dtype=tl.float32); dK4 = tl.zeros((BLOCK_B,), dtype=tl.float32)
    dS5 = tl.zeros((BLOCK_B,), dtype=tl.float32); dK5 = tl.zeros((BLOCK_B,), dtype=tl.float32)
    dS6 = tl.zeros((BLOCK_B,), dtype=tl.float32); dK6 = tl.zeros((BLOCK_B,), dtype=tl.float32)

    for idx in range(0, m_b):
        mb = tl.load(cl_mask_ptr + off + idx).to(tl.int32)
        c0 = (mb & 1) != 0;  f0 = tl.where(c0, p0, q0); s0 = tl.where(c0, 0.5, -0.5)
        c1 = (mb & 2) != 0;  f1 = tl.where(c1, p1, q1); s1 = tl.where(c1, 0.5, -0.5)
        c2 = (mb & 4) != 0;  f2 = tl.where(c2, p2, q2); s2 = tl.where(c2, 0.5, -0.5)
        c3 = (mb & 8) != 0;  f3 = tl.where(c3, p3, q3); s3 = tl.where(c3, 0.5, -0.5)
        c4 = (mb & 16) != 0; f4 = tl.where(c4, p4, q4); s4 = tl.where(c4, 0.5, -0.5)
        c5 = (mb & 32) != 0; f5 = tl.where(c5, p5, q5); s5 = tl.where(c5, 0.5, -0.5)
        c6 = (mb & 64) != 0; f6 = tl.where(c6, p6, q6); s6 = tl.where(c6, 0.5, -0.5)

        pr1 = f0; pr2 = pr1 * f1; pr3 = pr2 * f2; pr4 = pr3 * f3; pr5 = pr4 * f4; pr6 = pr5 * f5
        K = pr6 * f6
        su5 = f6; su4 = su5 * f5; su3 = su4 * f4; su2 = su3 * f3; su1 = su2 * f2; su0 = su1 * f1

        g0 = s0 * su0; g1 = s1 * pr1 * su1; g2 = s2 * pr2 * su2; g3 = s3 * pr3 * su3
        g4 = s4 * pr4 * su4; g5 = s5 * pr5 * su5; g6 = s6 * pr6

        S_b += K
        K2_b += K * K
        if MODE_ID >= 2:
            dS0 += g0; dS1 += g1; dS2 += g2; dS3 += g3; dS4 += g4; dS5 += g5; dS6 += g6
        if (MODE_ID == 0) or (MODE_ID == 1) or (MODE_ID == 4) or (MODE_ID == 5):
            dK0 += K * g0; dK1 += K * g1; dK2 += K * g2; dK3 += K * g3
            dK4 += K * g4; dK5 += K * g5; dK6 += K * g6

    if WANT_H2:
        S2_h = S_b * S_b
        C_p = K2_b / tl.maximum(S2_h, 1e-18)
        logm = tl.load(blk_logm_ptr + pid_blk)
        H2n = -tl.log(tl.maximum(C_p, 1e-12)) / logm
        act = S_b > 1e-6
        tl.atomic_add(h2_sum_ptr + b_offs, tl.where(act, H2n, 0.0), mask=b_mask)
        tl.atomic_add(h2_cnt_ptr + b_offs, act.to(tl.float32), mask=b_mask)

    if MODE_ID == 0:
        gh0 = -2.0 * dK0; gh1 = -2.0 * dK1; gh2 = -2.0 * dK2; gh3 = -2.0 * dK3
        gh4 = -2.0 * dK4; gh5 = -2.0 * dK5; gh6 = -2.0 * dK6
    elif MODE_ID == 1:
        cB = -2.0 * m_bf
        gh0 = cB * dK0; gh1 = cB * dK1; gh2 = cB * dK2; gh3 = cB * dK3
        gh4 = cB * dK4; gh5 = cB * dK5; gh6 = cB * dK6
    elif MODE_ID == 2:
        cA = -2.0 * S_b
        gh0 = cA * dS0; gh1 = cA * dS1; gh2 = cA * dS2; gh3 = cA * dS3
        gh4 = cA * dS4; gh5 = cA * dS5; gh6 = cA * dS6
    elif MODE_ID == 3:
        S2 = S_b * S_b
        r_b = tl.where(S2 > 1e-12, K2_b / tl.maximum(S2, 1e-12), 1.0)
        w_b = alpha_b + (1.0 - alpha_b) * m_bf * r_b
        cA = -2.0 * w_b * S_b
        gh0 = cA * dS0; gh1 = cA * dS1; gh2 = cA * dS2; gh3 = cA * dS3
        gh4 = cA * dS4; gh5 = cA * dS5; gh6 = cA * dS6
    elif MODE_ID == 4:
        S2 = S_b * S_b
        r_b = tl.where(S2 > 1e-12, K2_b / tl.maximum(S2, 1e-12), 1.0)
        w_b = alpha_b + (1.0 - alpha_b) * m_bf * r_b
        cA = -2.0 * (1.0 + alpha_b - w_b) * S_b
        cB = -2.0 * (1.0 - alpha_b) * m_bf
        gh0 = cA * dS0 + cB * dK0; gh1 = cA * dS1 + cB * dK1; gh2 = cA * dS2 + cB * dK2
        gh3 = cA * dS3 + cB * dK3; gh4 = cA * dS4 + cB * dK4; gh5 = cA * dS5 + cB * dK5
        gh6 = cA * dS6 + cB * dK6
    else:
        cA = -2.0 * alpha_b * S_b
        cB = -2.0 * (1.0 - alpha_b) * m_bf
        gh0 = cA * dS0 + cB * dK0; gh1 = cA * dS1 + cB * dK1; gh2 = cA * dS2 + cB * dK2
        gh3 = cA * dS3 + cB * dK3; gh4 = cA * dS4 + cB * dK4; gh5 = cA * dS5 + cB * dK5
        gh6 = cA * dS6 + cB * dK6

    if k_b > 0: tl.atomic_add(gs_ptr + v0 * B + b_offs, gh0, mask=b_mask)
    if k_b > 1: tl.atomic_add(gs_ptr + v1 * B + b_offs, gh1, mask=b_mask)
    if k_b > 2: tl.atomic_add(gs_ptr + v2 * B + b_offs, gh2, mask=b_mask)
    if k_b > 3: tl.atomic_add(gs_ptr + v3 * B + b_offs, gh3, mask=b_mask)
    if k_b > 4: tl.atomic_add(gs_ptr + v4 * B + b_offs, gh4, mask=b_mask)
    if k_b > 5: tl.atomic_add(gs_ptr + v5 * B + b_offs, gh5, mask=b_mask)
    if k_b > 6: tl.atomic_add(gs_ptr + v6 * B + b_offs, gh6, mask=b_mask)


class FastTritonAdaptDAG(sf.FastTritonSATDAG):
    """Adds static Proposition 4 spectral threshold alpha_b* per block."""
    def __init__(self, n, orig_clauses, lvls, fvars, cmap, rem_clauses, canon_blks):
        super().__init__(n, orig_clauses, lvls, fvars, cmap, rem_clauses, canon_blks)
        n_b = max(1, self.n_blk)
        alpha_fixed = np.full(n_b, ALPHA0, dtype=np.float32)
        alpha_adapt = np.full(n_b, ALPHA0, dtype=np.float32)
        n_smin = 0
        n_gt090 = 0
        for bi, (vt, cidxs, k_b, m_b) in enumerate(canon_blks):
            vpos = {v: j for j, v in enumerate(vt)}
            F = np.zeros((m_b, k_b), dtype=np.float64)
            for ri, ci in enumerate(cidxs):
                for lit in rem_clauses[ci]:
                    F[ri, vpos[abs(lit) - 1]] = 1.0 if lit > 0 else -1.0
            sF = F.sum(axis=0)
            if np.linalg.norm(sF) < 1e-9:
                lmin = float(np.linalg.eigvalsh(F.T @ F)[0])
                if lmin > 0.5 * m_b + 1e-9:
                    n_smin += 1
                    astar = min(1.0, 2.0 - float(m_b) / lmin)
                    if astar > ALPHA0:
                        n_gt090 += 1
                        alpha_adapt[bi] = astar
        self.n_smin = n_smin
        self.n_astar_gt090 = n_gt090
        self.alpha_fixed_t = torch.tensor(alpha_fixed, dtype=torch.float32, device=DEVICE)
        self.alpha_adapt_t = torch.tensor(alpha_adapt, dtype=torch.float32, device=DEVICE)

    @torch.no_grad()
    def eval_grad_pol(self, pol: str, s_free_dB: torch.Tensor, want_h2: bool = False):
        if pol == "reg_adapt":
            base_mode, alpha_t = "reg_090", self.alpha_adapt_t
        elif pol == "entropic_adapt":
            base_mode, alpha_t = "entropic", self.alpha_adapt_t
        else:
            base_mode, alpha_t = pol, self.alpha_fixed_t

        B = s_free_dB.shape[1]
        sigma, caches = self.forward_wires(s_free_dB)
        gs = torch.zeros((self.n, B), dtype=torch.float32, device=DEVICE)
        h2_sum = torch.zeros(B, dtype=torch.float32, device=DEVICE) if want_h2 else gs[:1, 0]
        h2_cnt = torch.zeros(B, dtype=torch.float32, device=DEVICE) if want_h2 else gs[:1, 0]

        if self.n_blk > 0:
            BLOCK_B = 128
            grid = (self.n_blk, (B + BLOCK_B - 1) // BLOCK_B)
            triton_block_eval_grad_adapt_kernel[grid](
                sigma, gs,
                self.blk_vars_t, self.blk_k_t, self.blk_m_t, self.blk_off_t, self.blk_logm_t,
                alpha_t, self.cl_mask_t, h2_sum, h2_cnt,
                B=B, BLOCK_B=BLOCK_B, MODE_ID=sf.MODE_TO_ID[base_mode], WANT_H2=want_h2,
            )

        if self.m_oth > 0:
            fac = 1.0 + self.oth_s.unsqueeze(2) * sigma[self.oth_v]
            K = self.oth_sc.unsqueeze(1) * fac.prod(dim=1)
            bw = -2.0 * self.oth_sc.unsqueeze(1) * K
            ko = self.oth_k
            for j in range(ko):
                po = torch.ones((self.m_oth, B), dtype=torch.float32, device=DEVICE)
                for r in range(ko):
                    if r != j: po.mul_(fac[:, r, :])
                gs.index_add_(0, self.oth_v[:, j], bw * self.oth_s[:, j].unsqueeze(1) * po)

        for il in range(len(self.gpu_levels) - 1, -1, -1):
            pk, clv = self.gpu_levels[il], caches[il]
            if "AND" in pk:
                o, i0, i1, s0, s1 = pk["AND"]; ta, tb = clv["AND"]
                go = gs[o].clone(); gs[o] = 0.0
                gs.index_add_(0, i0, go * (0.5 * s0 * (1.0 + tb)))
                gs.index_add_(0, i1, go * (0.5 * s1 * (1.0 + ta)))
            if "MAJ" in pk:
                o, i0, i1, i2, s0, s1, s2 = pk["MAJ"]; ta, tb, tc = clv["MAJ"]
                go = gs[o].clone(); gs[o] = 0.0
                gs.index_add_(0, i0, go * (0.5 * s0 * (1.0 - tb * tc)))
                gs.index_add_(0, i1, go * (0.5 * s1 * (1.0 - ta * tc)))
                gs.index_add_(0, i2, go * (0.5 * s2 * (1.0 - ta * tb)))
            if "XOR1" in pk:
                xo, i0, xcs, _ = pk["XOR1"]
                go = gs[xo].clone(); gs[xo] = 0.0; gs.index_add_(0, i0, go * xcs)
            if "XOR2" in pk:
                xo, i0, i1, xcs, _ = pk["XOR2"]; s0v, s1v = clv["XOR2"]
                go = gs[xo].clone(); gs[xo] = 0.0; gx = go * xcs
                gs.index_add_(0, i0, gx * s1v); gs.index_add_(0, i1, gx * s0v)
            if "XORK" in pk:
                xo, xi, _, xm_f, xcs, _, G, mk = pk["XORK"]; vals = clv["XORK"]
                go = gs[xo].clone(); gs[xo] = 0.0; gx = go * xcs
                for j in range(mk):
                    po = torch.ones((G, B), dtype=torch.float32, device=DEVICE)
                    for r in range(mk):
                        if r != j: po.mul_(vals[:, r, :])
                    gs.index_add_(0, xi[:, j], gx * po * xm_f[:, j].unsqueeze(1))

        return gs[self.free_t], ((h2_sum, h2_cnt) if want_h2 else None)


def build_epfl_adapt(sp: dict, sd_seed: int) -> FastTritonAdaptDAG:
    path = os.path.join(EPFL_REPO, sp["rel_path"])
    inputs, outputs, gates = sc.parse_blif_safe(path)
    sel_out = outputs if sp["out_indices"] is None else [outputs[i] for i in sp["out_indices"] if i < len(outputs)]
    sel_in, sel_out, sub_gates = sc.extract_subcone(inputs, outputs, gates, sel_out)
    n_in = len(sel_in)
    rng = np.random.default_rng(sd_seed)
    lo, hi = int(round(0.40 * n_in)), int(round(0.60 * n_in))
    while True:
        ib = rng.integers(0, 2, size=n_in)
        if lo <= int(ib.sum()) <= hi or n_in < 4:
            break
    in_dict = {nm: int(ib[j]) for j, nm in enumerate(sel_in)}
    sim = sc.simulate_blif(sel_in, sel_out, sub_gates, in_dict)
    out_dict = {o: sim[o] for o in sel_out}
    nv, clauses, var_of = sc.blif_cone_to_cnf(sel_in, sel_out, sub_gates, out_dict, max_lut_k=6)
    if sp.get("fix_in", 0) > 0:
        for nm in sel_in[:sp["fix_in"]]:
            v = var_of[nm]
            clauses.append([v] if in_dict[nm] == 1 else [-v])
    ok, lv, fv, cm, rem, _ = sc.compile_geo_elim_v2(nv, clauses, K_lin=sc.K_LIN_V2, tau_J=-2.5)
    assert ok
    canon_blks = sc.extract_all_canonical_blocks(rem, max_k=7)
    return FastTritonAdaptDAG(nv, clauses, lv, fv, cm, rem, canon_blks)


@torch.no_grad()
def run_exact_check_solver(
    dag: FastTritonAdaptDAG,
    pol: str,
    optimizer: str,
    lr: float,
    max_steps: int,
    record_at: Tuple[int, ...] = (120, 500),
    check_every: int = 1,
    mu: float = 0.70,
    B: int = BATCH,
    seed: int = 42,
):
    """Exact every-step SAT check; returns snapshots at all requested horizons in record_at."""
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
    s = torch.empty((B, dag.d), dtype=torch.float32).uniform_(-0.85, 0.85, generator=gen).t().contiguous().to(DEVICE)

    ever = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    first_step_t = torch.full((B,), -1, dtype=torch.int32, device=DEVICE)
    best_unsat = torch.full((B,), 10**9, dtype=torch.int32, device=DEVICE)
    x_witness = None
    horizon_snaps = {}

    if optimizer == "adam":
        m1 = torch.zeros_like(s); m2 = torch.zeros_like(s); b1, b2 = 0.9, 0.999
    elif optimizer == "norm_mom":
        vel = torch.zeros_like(s)

    def _snap(st_label, uns_cur):
        _, h2_info = dag.eval_grad_pol(pol, s, want_h2=True)
        h2_sum, h2_cnt = h2_info
        unsol = ~ever
        h2_u = float(h2_sum[unsol].sum().item() / max(1.0, float(h2_cnt[unsol].sum().item()))) if (dag.n_blk > 0 and unsol.any() and h2_cnt[unsol].sum().item() > 0) else None
        p_spin = torch.clamp(0.5 * (1.0 + s), min=1e-7, max=1.0 - 1e-7)
        h_spin = -(p_spin * torch.log2(p_spin) + (1.0 - p_spin) * torch.log2(1.0 - p_spin))
        hsp_u = float(h_spin[:, unsol].mean().item()) if unsol.any() else None
        hits = int(ever.sum().item())
        tot_u = max(1, dag.n_blk + dag.m_oth)
        horizon_snaps[st_label] = dict(
            hit_rate=hits / B, hits_total=hits,
            first_step=int(first_step_t[ever].min().item()) if hits > 0 else -1,
            final_unsat_mean=round(float(uns_cur.float().mean().item()), 3),
            final_unsat_frac=round(float(uns_cur.float().mean().item()) / tot_u, 5),
            best_unsat_min=int(best_unsat.min().item()),
            H2_unsol=round(h2_u, 4) if h2_u is not None else None,
            H_spin_unsol=round(hsp_u, 4) if hsp_u is not None else None,
        )

    for step in range(max_steps):
        if step % check_every == 0:
            ok, x_cur, uns = dag.check_fast(s)
            best_unsat = torch.minimum(best_unsat, uns)
            newly = ok & (~ever)
            ever |= ok
            first_step_t = torch.where(newly, torch.tensor(step, dtype=torch.int32, device=DEVICE), first_step_t)
            if x_witness is None and newly.any():
                idx0 = int(torch.nonzero(newly, as_tuple=False)[0].item())
                x_witness = x_cur[:, idx0].cpu().numpy()

        ds, _ = dag.eval_grad_pol(pol, s, want_h2=False)
        if optimizer == "normgd":
            gn = torch.sqrt((ds * ds).sum(dim=0, keepdim=True) + 1e-16)
            s.add_(ds / (gn + 1e-8), alpha=lr).clamp_(-1.0, 1.0)
        elif optimizer == "norm_mom":
            gn = torch.sqrt((ds * ds).sum(dim=0, keepdim=True) + 1e-16)
            vel.mul_(mu).add_(ds / (gn + 1e-8), alpha=1.0 - mu)
            s.add_(vel, alpha=lr).clamp_(-1.0, 1.0)
        elif optimizer == "adam":
            m1.mul_(b1).add_(ds, alpha=1.0 - b1)
            m2.mul_(b2).addcmul_(ds, ds, value=1.0 - b2)
            bc1 = 1.0 - (b1 ** (step + 1)); bc2 = 1.0 - (b2 ** (step + 1))
            s.addcdiv_(m1, torch.sqrt(m2 / bc2).add_(1e-8), value=lr / bc1).clamp_(-1.0, 1.0)
        else:
            raise ValueError(optimizer)

        st_after = step + 1
        if st_after in record_at:
            ok_s, x_s, uns_s = dag.check_fast(s)
            best_unsat = torch.minimum(best_unsat, uns_s)
            newly_s = ok_s & (~ever)
            ever |= ok_s
            first_step_t = torch.where(newly_s, torch.tensor(st_after, dtype=torch.int32, device=DEVICE), first_step_t)
            if x_witness is None and newly_s.any():
                idx0 = int(torch.nonzero(newly_s, as_tuple=False)[0].item())
                x_witness = x_s[:, idx0].cpu().numpy()
            _snap(st_after, uns_s)

    sc.sync_device()
    gpu_ms = 1000.0 * (time.perf_counter() - t0)
    if ever.any():
        assert x_witness is not None and sc.verify_cnf(dag.orig_clauses, x_witness), "CPU VERIFY FAILED!"
    return horizon_snaps, round(gpu_ms, 1)


def main():
    t_all = time.perf_counter()
    torch.manual_seed(2026)
    np.random.seed(2026)
    if not os.path.exists(EPFL_REPO):
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/lsils/benchmarks.git", EPFL_REPO], check=True)

    results = dict(
        env=dict(gpu=GPU_NAME, device=str(DEVICE), torch=torch.__version__, triton=triton.__version__, batch=BATCH),
        f1_exact_ce1=[],
        f4_spectral_adaptive=[],
    )
    emit("ENV_F_FIX", **results["env"])

    # --- PART F1-EXACT: 30 EPFL LUT-6 at check_every=1 (uniform every-step checking!) ---
    t_f1 = time.perf_counter()
    POLS_F1 = ("sq_cl", "m_sq_cl", "sq_agg", "reweight", "entropic", "reg_090", "reg_adapt")
    for sp in se.EPFL_REP6:
        t_c = time.perf_counter()
        for idx, sd_seed in enumerate(sd.EPFL_SEEDS):
            dag = build_epfl_adapt(sp, sd_seed)
            for opt_name, lr_v, max_st, rec_at in (
                ("adam",     0.10, 500, (120, 500)),
                ("normgd",   0.20, 500, (120, 500)),
                ("adam",     0.05, 120, (120,)),
                ("norm_mom", 0.20, 120, (120,)),
            ):
                for pol in POLS_F1:
                    snaps, gms = run_exact_check_solver(
                        dag, pol, opt_name, lr_v, max_st, record_at=rec_at, check_every=1, seed=42 + idx
                    )
                    for hz, sdict in snaps.items():
                        results["f1_exact_ce1"].append(dict(
                            circuit=sp["name"], instance=idx, seed=sd_seed,
                            d_free=dag.d, n_blks=dag.n_blk, n_smin=dag.n_smin, n_astar_gt090=dag.n_astar_gt090,
                            optimizer=opt_name, lr=lr_v, horizon=hz, check_every=1, policy=pol,
                            run_gpu_ms=gms, **sdict,
                        ))
        emit("F1_EXACT_CIRC_DONE", circuit=sp["name"], sec=round(time.perf_counter() - t_c, 2))
        save_ckpt(results, f"f1_exact_{sp['name']}")
    emit("STAGE_DONE", stage="f1_exact_ce1", sec=round(time.perf_counter() - t_f1, 2))

    # --- PART F4: Spectral-Adaptive alpha_b = max(0.90, alpha_b*) on voter, bar, max ---
    t_f4 = time.perf_counter()
    F4_SPECS = [
        dict(name="voter_sz_all", family="voter", rel_path="best_results/size/voter_size_2026.blif", out_indices=None),
        dict(name="bar_sz_all",   family="bar",   rel_path="best_results/size/bar_size_2015.blif",   out_indices=None),
        dict(name="max_sz_all",   family="max",   rel_path="best_results/size/max_size_2024.blif",   out_indices=None),
    ]
    POLS_F4 = ("sq_cl", "sq_agg", "entropic", "reg_090", "entropic_adapt", "reg_adapt")
    for sp in F4_SPECS:
        t_c = time.perf_counter()
        for idx, sd_seed in enumerate((100, 101, 102)):
            dag = build_epfl_adapt(sp, sd_seed)
            for opt_name, lr_v in (("normgd", 0.20), ("adam", 0.10)):
                for pol in POLS_F4:
                    snaps, gms = run_exact_check_solver(
                        dag, pol, opt_name, lr_v, 1000, record_at=(1000,), check_every=10, seed=42 + idx
                    )
                    results["f4_spectral_adaptive"].append(dict(
                        circuit=sp["name"], family=sp["family"], instance=idx, seed=sd_seed,
                        d_free=dag.d, n_blks=dag.n_blk, n_smin=dag.n_smin, n_astar_gt090=dag.n_astar_gt090,
                        optimizer=opt_name, lr=lr_v, horizon=1000, check_every=10, policy=pol,
                        run_gpu_ms=gms, **snaps[1000],
                    ))
        emit("F4_CIRC_DONE", circuit=sp["name"], n_smin=dag.n_smin, n_astar_gt090=dag.n_astar_gt090, sec=round(time.perf_counter() - t_c, 2))
        save_ckpt(results, f"f4_{sp['name']}")
    emit("STAGE_DONE", stage="f4_spectral_adaptive", sec=round(time.perf_counter() - t_f4, 2))

    save_ckpt(results, "session_f_fix_final")
    emit("SESSION_F_FIX_COMPLETE", total_sec=round(time.perf_counter() - t_all, 2), out_json=OUT_JSON)


if __name__ == "__main__":
    main()
