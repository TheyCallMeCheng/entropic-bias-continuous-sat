#!/usr/bin/env python3
"""
COLAB T4 SESSION E — Causal Mechanism Isolation (M1, M2, M3 from Peer Review #3).

Tests three surgical causal questions cleanly on CUDA T4 with full incremental checkpoints:

  M2 — Exact Stop-Gradient / Detach Decomposition of E_reg_090 = w_b(h) * S_b^2:
       where w_b(h) = alpha + (1 - alpha) * m_b * (K2_b / S_b^2)
                    = 1 + (1 - alpha) * chi^2(p_b || U_{F_b}),  alpha = 0.90.
       Gradient decomposition:
         nabla E_reg_090,b = w_b * nabla(S_b^2) + S_b^2 * nabla(w_b)
       Five exact descent fields compared under matched seeds & globally fixed weights (noERT):
         1. sq_agg      : -nabla(S_b^2)                         [pure block aggregation]
         2. reweight    : -sg(w_b) * nabla(S_b^2)               [dynamic block reweighting only]
         3. reweight_mn : -sg(w_b / w_bar) * nabla(S_b^2)       [mean-normalized relative reweighting, Heun]
         4. entropic    : -nabla(S_b^2) - S_b^2 * nabla(w_b)    [entropic gradient correction only]
         5. reg_090     : -w_b * nabla(S_b^2) - S_b^2 * nabla(w_b) [full E_reg_090]
       Identity verified to < 1e-6 before running:
         g(reweight) + g(entropic) - g(sq_agg) == g(reg_090).

  M1 — Survivor-Bias-Free & Pre-Hit Rényi-2 Entropy Audit:
       On identical initial trajectory batches (B = 4096) across {sq_cl, m_sq_cl, sq_agg, reg_090, ...}:
         - Unconditional pre-hit H_2(p)/ln(m_b) at t in {0, 5, 10, 20} (with exact solved_at_t rate)
         - Common-failure intersection (EXACT same initial seeds failing under ALL core energies)
           across t in {0, 5, 10, 20, 40, 80, 120} -> zero survivor bias!
         - Also reports per-method all / unsolved / solved strata and mean dynamic weight w_b.

  M3 — Direct Variable Polarization & Decision Entropy Diagnostics:
       Tracks directly on free variables z in [-1, 1]^d at t in {0, 5, 10, 20, 40, 80, 120}:
         - mean_abs_z      = (1/d) sum_i |z_i|
         - frac_corner_z   = (1/d) sum_i 1[|z_i| > 0.90]
         - H_spin          = (1/d) sum_i H_bin((1 + z_i)/2) in [0, 1] bits
         - unsat_cl_frac   = fraction of remaining CNF clauses violated by sign(z)
         - unsat_cl_cnt    = mean count of violated clauses by sign(z)
         - flips_cum       = cumulative mean sign flips per variable across [0, t]

Stages (checkpointed after every circuit / stage to OUT_JSON):
  - E1a: 30 EPFL LUT-6 (6 rep circuits x 5 seeds), NormGD eta=0.20 (noERT), 6 policies + M1/M3
  - E2 : ALL 50 B_4 orbits x 3 seeds (150 circuits), M2 ablation under Heun (5) + NormGD eta=0.20 (4)
  - E1b: 30 EPFL LUT-6 (6 rep circuits x 5 seeds), Heun dt=0.12 (noERT), 7 policies + M1/M3
  - E1c: 30 EPFL LUT-6 (6 rep circuits x 5 seeds), NormGD eta=0.35 (noERT), 4 M2 policies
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/tmp"
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import colab_session_c_mechanisms as sc
import colab_session_d_v3 as sd

DEVICE = sc.DEVICE
GPU_NAME = sc.GPU_NAME
BATCH = sc.BATCH
STEPS = sc.STEPS
DT_MAX = sc.DT_MAX
EPFL_REPO = sc.EPFL_REPO
OUT_JSON = os.environ.get("EXP6_OUT_JSON", "/tmp/risultati_exp6_causal.json")
ALPHA = 0.90

AUDIT_STEPS_E = (0, 5, 10, 20, 40, 80, 120)
EPFL_REP6 = [spec for spec in sd.EPFL_ALL11 if spec["name"] in sd.EPFL_REP6_NAMES]
EPFL_SEEDS = sd.EPFL_SEEDS
ORBIT_SEEDS = sd.ORBIT_SEEDS

print(f"BOOT_SESSION_E | Device: {DEVICE} ({GPU_NAME}) | PyTorch: {torch.__version__} | OUT: {OUT_JSON}", flush=True)


def emit(event, **values):
    print(event, json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


def save_ckpt(results: dict, tag: str):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, separators=(",", ":"))
    os.replace(tmp, OUT_JSON)
    emit("CKPT_SAVED", tag=tag, path=OUT_JSON, bytes=os.path.getsize(OUT_JSON))


# ---------------------------------------------------------------------------
# 1. Spin / Decision Entropy Helpers (M3)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_spin_stats(s_free: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-trajectory (B,) mean |z_i|, fraction |z_i|>0.9, and binary decision entropy H_spin in [0,1] bits."""
    abs_z = s_free.abs()
    mean_abs_z = abs_z.mean(dim=1)
    frac_corner = (abs_z > 0.90).float().mean(dim=1)
    p = torch.clamp(0.5 * (1.0 + s_free), min=1e-7, max=1.0 - 1e-7)
    h_bin = -(p * torch.log2(p) + (1.0 - p) * torch.log2(1.0 - p))
    h_spin = h_bin.mean(dim=1)
    return mean_abs_z, frac_corner, h_spin


# ---------------------------------------------------------------------------
# 2. Extended K4 Evaluator for M2 Stop-Gradient Decomposition
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_k4_m2(dag: sc.FastK4BlockDAG, s_free: torch.Tensor, mode: str, alpha: float = ALPHA):
    """
    Computes exact descent field ds = -g for K4 canonical blocks under M2 modes:
      - 'sq_agg'      : -nabla(S_b^2)
      - 'reweight'    : -sg(w_b) * nabla(S_b^2)
      - 'reweight_mn' : -sg(w_b / w_bar) * nabla(S_b^2)
      - 'entropic'    : -nabla(S_b^2) - S_b^2 * nabla(w_b)
      - 'reg_090'     : -nabla(w_b * S_b^2) = -alpha*nabla(S_b^2) - (1-alpha)*m*nabla(E_cl)
    Returns (E_ref, ds) where ds has shape (B, d).
    """
    B = s_free.shape[0]
    sigma, caches = dag.forward_wires(s_free)
    nb, m = dag.n_blk, dag.m_per_blk
    mf = float(m)
    hb = sigma[:, dag.blk_vars]
    p_pos = 0.5 * (1.0 + hb)
    p_neg = 0.5 * (1.0 - hb)
    p0_p, p1_p, p2_p, p3_p = p_pos[:, :, 0], p_pos[:, :, 1], p_pos[:, :, 2], p_pos[:, :, 3]
    p0_n, p1_n, p2_n, p3_n = p_neg[:, :, 0], p_neg[:, :, 1], p_neg[:, :, 2], p_neg[:, :, 3]

    q01 = torch.stack([p0_p * p1_p, p0_p * p1_n, p0_n * p1_p, p0_n * p1_n], dim=2)
    q23 = torch.stack([p2_p * p3_p, p2_p * p3_n, p2_n * p3_p, p2_n * p3_n], dim=2)
    KF = (q01.unsqueeze(3) * q23.unsqueeze(2)) * dag.M16  # (B, nb, 4, 4)
    S_b = KF.sum(dim=(2, 3))                              # (B, nb)
    K2_b = (KF * KF).sum(dim=(2, 3))                      # (B, nb)
    S2_b = S_b * S_b
    r_b = torch.where(S2_b > 1e-12, K2_b / torch.clamp(S2_b, min=1e-12), torch.ones_like(S_b))
    w_b = alpha + (1.0 - alpha) * mf * r_b                # (B, nb) in [1, alpha + (1-alpha)*m]

    if mode == "sq_agg":
        E_ref = S2_b.sum(dim=1)
        w_coef = -2.0 * dag.M16 * S_b.view(B, nb, 1, 1)
    elif mode == "reweight":
        E_ref = (w_b * S2_b).sum(dim=1)
        w_coef = -2.0 * dag.M16 * (w_b * S_b).view(B, nb, 1, 1)
    elif mode == "reweight_mn":
        act = (S_b > 1e-6).float()
        act_cnt = act.sum(dim=1, keepdim=True)
        w_bar = (w_b * act).sum(dim=1, keepdim=True) / torch.clamp(act_cnt, min=1.0)
        w_bar = torch.where(act_cnt > 0.0, w_bar, torch.ones_like(w_bar))
        w_norm = w_b / w_bar
        E_ref = (w_norm * S2_b).sum(dim=1)
        w_coef = -2.0 * dag.M16 * (w_norm * S_b).view(B, nb, 1, 1)
    elif mode == "entropic":
        E_ref = (S2_b + (w_b - 1.0) * S2_b).sum(dim=1)  # reference scalar only
        w_coef = -2.0 * (
            dag.M16 * ((1.0 + alpha - w_b) * S_b).view(B, nb, 1, 1)
            + (1.0 - alpha) * mf * KF
        )
    elif mode == "reg_090":
        E_ref = (alpha * S2_b + (1.0 - alpha) * mf * K2_b).sum(dim=1)
        w_coef = -2.0 * (
            alpha * dag.M16 * S_b.view(B, nb, 1, 1)
            + (1.0 - alpha) * mf * KF
        )
    else:
        raise ValueError(mode)

    A01 = (w_coef * q23.unsqueeze(2)).sum(dim=3)
    A23 = (w_coef * q01.unsqueeze(3)).sum(dim=2)
    gh = torch.stack([
        0.5 * ((A01[:, :, 0] - A01[:, :, 2]) * p1_p + (A01[:, :, 1] - A01[:, :, 3]) * p1_n),
        0.5 * ((A01[:, :, 0] - A01[:, :, 1]) * p0_p + (A01[:, :, 2] - A01[:, :, 3]) * p0_n),
        0.5 * ((A23[:, :, 0] - A23[:, :, 2]) * p3_p + (A23[:, :, 1] - A23[:, :, 3]) * p3_n),
        0.5 * ((A23[:, :, 0] - A23[:, :, 1]) * p2_p + (A23[:, :, 2] - A23[:, :, 3]) * p2_n),
    ], dim=2)
    gs = torch.zeros((B, dag.n), dtype=torch.float32, device=DEVICE)
    gs.index_add_(1, dag.blk_vars_flat, gh.reshape(B, -1))

    # Backprop through DAG gate levels (exact match with FastK4BlockDAG.eval_mode)
    for il in range(len(dag.gpu_levels) - 1, -1, -1):
        pk, clv = dag.gpu_levels[il], caches[il]
        if "AND" in pk:
            o, i0, i1, s0, s1 = pk["AND"]; ta, tb = clv["AND"]
            go = gs[:, o].clone(); gs[:, o] = 0.0
            gs.index_add_(1, i0, go * (0.5 * s0 * (1.0 + tb)))
            gs.index_add_(1, i1, go * (0.5 * s1 * (1.0 + ta)))
        if "MAJ" in pk:
            o, i0, i1, i2, s0, s1, s2 = pk["MAJ"]; ta, tb, tc = clv["MAJ"]
            go = gs[:, o].clone(); gs[:, o] = 0.0
            gs.index_add_(1, i0, go * (0.5 * s0 * (1.0 - tb * tc)))
            gs.index_add_(1, i1, go * (0.5 * s1 * (1.0 - ta * tc)))
            gs.index_add_(1, i2, go * (0.5 * s2 * (1.0 - ta * tb)))
        if "XOR2" in pk:
            xo, i0, i1, xcs, _ = pk["XOR2"]; s0v, s1v = clv["XOR2"]
            go = gs[:, xo].clone(); gs[:, xo] = 0.0; gx = go * xcs.unsqueeze(0)
            gs.index_add_(1, i0, gx * s1v); gs.index_add_(1, i1, gx * s0v)

    return E_ref, gs[:, dag.free_t]


@torch.no_grad()
def run_k4_m2(
    dag: sc.FastK4BlockDAG,
    mode: str,
    integrator: str = "heun",
    dt: float = DT_MAX,
    step_cap: float = 0.35,
    eta: float = 0.20,
    B: int = BATCH,
    max_steps: int = STEPS,
    seed: int = 42,
):
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
    s = torch.empty((B, dag.d), dtype=torch.float32).uniform_(-0.85, 0.85, generator=gen).to(DEVICE)
    ever = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    ok_s0 = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    first_step_t = torch.full((B,), -1, dtype=torch.int32, device=DEVICE)
    x_saved = torch.zeros((B, dag.n), dtype=torch.int32, device=DEVICE)
    gn_s0_t = None
    cap_hits_t = torch.zeros((), dtype=torch.float32, device=DEVICE)

    for step in range(max_steps):
        if step % 6 == 0 or step == max_steps - 1:
            ok, x_cur = dag.check(s)
            if step == 0:
                ok_s0 = ok.clone()
            newly = ok & (~ever)
            ever |= ok
            first_step_t = torch.where(newly, torch.tensor(step, dtype=torch.int32, device=DEVICE), first_step_t)
            x_saved = torch.where(newly.unsqueeze(1), x_cur, x_saved)

        _, ds1 = eval_k4_m2(dag, s, mode)
        if integrator == "heun":
            gn1 = torch.sqrt(torch.mean(ds1 * ds1, dim=1, keepdim=True) + 1e-12)
            if step == 0:
                gn_s0_t = gn1.mean()
            raw_dt1 = step_cap / gn1
            cap_hits_t = cap_hits_t + (raw_dt1 < dt).float().mean()
            dt1 = torch.clamp(raw_dt1, max=dt)
            sm = torch.clamp(s + dt1 * ds1, -1.0, 1.0)
            _, ds2 = eval_k4_m2(dag, sm, mode)
            gn2 = torch.sqrt(torch.mean(ds2 * ds2, dim=1, keepdim=True) + 1e-12)
            dt2 = torch.minimum(dt1, step_cap / gn2)
            s = torch.clamp(s + 0.5 * dt2 * (ds1 + ds2), -1.0, 1.0)
        elif integrator == "normgd":
            gn_l2 = torch.sqrt((ds1 * ds1).sum(dim=1, keepdim=True) + 1e-16)
            if step == 0:
                gn_s0_t = gn_l2.mean()
            s = torch.clamp(s + eta * ds1 / (gn_l2 + 1e-8), -1.0, 1.0)
        else:
            raise ValueError(integrator)

    ok_f, x_f = dag.check(s)
    newly_f = ok_f & (~ever)
    ever |= ok_f
    first_step_t = torch.where(newly_f, torch.tensor(max_steps, dtype=torch.int32, device=DEVICE), first_step_t)
    x_saved = torch.where(newly_f.unsqueeze(1), x_f, x_saved)

    sc.sync_device()
    gpu_ms = 1000.0 * (time.perf_counter() - t0)
    hits = int(ever.sum().item())
    hits_s0 = int(ok_s0.sum().item())
    hits_grad = int((ever & (~ok_s0)).sum().item())
    first_step = -1
    if hits > 0:
        first_step = int(first_step_t[ever].min().item())
        idx0 = int(torch.nonzero(ever, as_tuple=False)[0].item())
        assert sc.verify_cnf(dag.orig_clauses, x_saved[idx0].cpu().numpy()), "K4 M2 CPU VERIFY FAILED!"
    return dict(
        hit_rate=hits / B, hits_total=hits, hits_s0=hits_s0, hits_grad=hits_grad,
        first_step=first_step, gpu_ms=round(gpu_ms, 1),
        gn_s0=round(float(gn_s0_t.item()), 6),
        cap_frac=round(float(cap_hits_t.item()) / max_steps, 4) if integrator == "heun" else 0.0,
    )


# ---------------------------------------------------------------------------
# 3. Extended EPFL Engine for M1 + M2 + M3
# ---------------------------------------------------------------------------
class FastEPFLCausalDAG(sd.FastEPFLV3DAG):
    """Extends FastEPFLV3DAG with M2 stop-gradient fields and M1/M3 per-trajectory diagnostics."""

    @torch.no_grad()
    def check_with_unsat(self, s_free: torch.Tensor):
        """Returns (ok_rem, x, unsat_cl_frac, unsat_cl_cnt) for rounded sign(s_free)."""
        x_free_bits = (s_free < 0.0).to(torch.int32)
        B = x_free_bits.shape[0]
        x = self.const_bits.unsqueeze(0).expand(B, self.n).clone()
        if self.d > 0:
            x[:, self.free_t] = x_free_bits
        for pk in self.gpu_levels:
            if "AND" in pk:
                o, i0, i1, s0, s1 = pk["AND"]
                x[:, o] = torch.where(s0 > 0, x[:, i0], 1 - x[:, i0]) & torch.where(s1 > 0, x[:, i1], 1 - x[:, i1])
            if "MAJ" in pk:
                o, i0, i1, i2, s0, s1, s2 = pk["MAJ"]
                x[:, o] = ((torch.where(s0 > 0, x[:, i0], 1 - x[:, i0])
                            + torch.where(s1 > 0, x[:, i1], 1 - x[:, i1])
                            + torch.where(s2 > 0, x[:, i2], 1 - x[:, i2])) >= 2).to(torch.int32)
            if "XOR1" in pk:
                xo, i0, _, xcb = pk["XOR1"]; x[:, xo] = x[:, i0] ^ xcb.unsqueeze(0)
            if "XOR2" in pk:
                xo, i0, i1, _, xcb = pk["XOR2"]; x[:, xo] = x[:, i0] ^ x[:, i1] ^ xcb.unsqueeze(0)
            if "XORK" in pk:
                xo, xi, xm, _, _, _, xcb, _, _ = pk["XORK"]
                xv_in = x[:, xi] * xm.unsqueeze(0).to(torch.int32)
                x[:, xo] = (xv_in.sum(dim=2).to(torch.int32) + xcb.unsqueeze(0)) & 1
        rv = x[:, self.rem_v_all]
        cl_sat = (
            ((self.rem_s_i8_all.unsqueeze(0) > 0) & (rv == 1))
            | ((self.rem_s_i8_all.unsqueeze(0) < 0) & (rv == 0))
        ).any(dim=2)
        ok_rem = cl_sat.all(dim=1)
        unsat_f = (~cl_sat).float()
        return ok_rem, x, unsat_f.mean(dim=1), unsat_f.sum(dim=1)

    @torch.no_grad()
    def _eval_pack_causal(self, pk, mode: str, sigma, a_slice, scale_1d, alpha: float,
                          gs, E_tot, want_traj: bool = False):
        m = pk["m"]
        if m == 0:
            return None
        B = sigma.shape[0]; k = pk["k"]
        factors = 1.0 + pk["cs"].unsqueeze(0) * sigma[:, pk["cv"]]
        K = pk["csc"].unsqueeze(0) * factors.prod(dim=2)

        S_b = None
        K2_b = None
        w_b = None
        if pk["n_blk"] > 0 and (want_traj or mode in ("reweight", "reweight_mn", "entropic", "reg_090", "sq_agg")):
            S_b = torch.mm(K, pk["blk_mat"])
        if pk["n_blk"] > 0 and (want_traj or mode in ("reweight", "reweight_mn", "entropic")):
            K2_b = torch.mm(K * K, pk["blk_mat"])
            S2_b = S_b * S_b
            r_b = torch.where(S2_b > 1e-12, K2_b / torch.clamp(S2_b, min=1e-12), torch.ones_like(S_b))
            w_b = alpha + (1.0 - alpha) * self.blk_m_t.unsqueeze(0) * r_b

        traj = None
        if want_traj and pk["n_blk"] > 0:
            C_p = K2_b / torch.clamp(S_b * S_b, min=1e-18)
            H2n = -torch.log(torch.clamp(C_p, min=1e-12)) / self.blk_log_m_t.unsqueeze(0)
            act6 = S_b > 1e-6
            act3 = S_b > 1e-3
            w_lt015 = (
                (sigma[:, self.w_blk_t].abs() < 0.15).float().mean(dim=1)
                if self.w_blk_t is not None
                else torch.zeros(B, device=DEVICE)
            )
            traj = dict(
                h2_sum6=(H2n * act6.float()).sum(dim=1),
                cnt6=act6.float().sum(dim=1),
                h2_sum3=(H2n * act3.float()).sum(dim=1),
                cnt3=act3.float().sum(dim=1),
                wb_sum6=(w_b * act6.float()).sum(dim=1),
                sf_mean=S_b.mean(dim=1),
                w_lt015=w_lt015,
                nb=pk["n_blk"],
            )

        if mode == "sq_cl":
            w_eff = a_slice if scale_1d is None else (a_slice * scale_1d.unsqueeze(0))
            K2 = K * K
            E_tot.add_((w_eff * K2).sum(dim=1))
            bw = -2.0 * pk["csc"].unsqueeze(0) * w_eff * K
        elif mode == "sq_agg":
            c2b = pk["c2b"]
            E_tot.add_((S_b * S_b).sum(dim=1))
            bw = -2.0 * pk["csc"].unsqueeze(0) * S_b[:, c2b]
        elif mode == "reweight":
            c2b = pk["c2b"]
            E_tot.add_((w_b * S_b * S_b).sum(dim=1))
            bw = -2.0 * pk["csc"].unsqueeze(0) * (w_b * S_b)[:, c2b]
        elif mode == "reweight_mn":
            c2b = pk["c2b"]
            act = (S_b > 1e-6).float()
            act_cnt = act.sum(dim=1, keepdim=True)
            w_bar = (w_b * act).sum(dim=1, keepdim=True) / torch.clamp(act_cnt, min=1.0)
            w_bar = torch.where(act_cnt > 0.0, w_bar, torch.ones_like(w_bar))
            w_norm = w_b / w_bar
            E_tot.add_((w_norm * S_b * S_b).sum(dim=1))
            bw = -2.0 * pk["csc"].unsqueeze(0) * (w_norm * S_b)[:, c2b]
        elif mode == "entropic":
            c2b = pk["c2b"]
            E_tot.add_((w_b * S_b * S_b).sum(dim=1))
            bw = -2.0 * pk["csc"].unsqueeze(0) * (
                ((1.0 + alpha - w_b) * S_b)[:, c2b]
                + (1.0 - alpha) * self.cl_m_t.unsqueeze(0) * K
            )
        elif mode == "reg_090":
            c2b = pk["c2b"]
            K2 = K * K
            E_blk = alpha * (S_b * S_b).sum(dim=1) + (1.0 - alpha) * (self.cl_m_t.unsqueeze(0) * K2).sum(dim=1)
            E_tot.add_(E_blk)
            bw = -2.0 * pk["csc"].unsqueeze(0) * (
                alpha * S_b[:, c2b] + (1.0 - alpha) * self.cl_m_t.unsqueeze(0) * K
            )
        else:
            raise ValueError(mode)

        fs = [factors[:, :, j] for j in range(k)]
        pref = [None] * k; pref[0] = torch.ones((B, m), dtype=torch.float32, device=DEVICE)
        for j in range(1, k):
            pref[j] = pref[j - 1] * fs[j - 1]
        suff = [None] * k; suff[k - 1] = torch.ones((B, m), dtype=torch.float32, device=DEVICE)
        for j in range(k - 2, -1, -1):
            suff[j] = suff[j + 1] * fs[j + 1]
        d_raw = torch.stack([bw * (pref[j] * suff[j]) for j in range(k)], dim=2)
        if pk["scatter_mat"] is not None:
            gs.addmm_(d_raw.reshape(B, -1), pk["scatter_mat"])
        else:
            gs.index_add_(1, pk["cv_flat"], (d_raw * pk["cs"].unsqueeze(0)).reshape(B, -1))
        return traj

    @torch.no_grad()
    def eval_causal(self, pol: str, s_free: torch.Tensor, alpha: float = ALPHA, want_traj: bool = False):
        """Evaluates descent field under globally fixed non-block weights (a_oth == 1, noERT)."""
        B = s_free.shape[0]
        if pol == "sq_cl":
            mode, scale_1d = "sq_cl", None
        elif pol == "m_sq_cl":
            mode, scale_1d = "sq_cl", self.cl_m_t
        elif pol in ("sq_agg", "reweight", "reweight_mn", "entropic", "reg_090"):
            mode, scale_1d = pol, None
        else:
            raise ValueError(pol)

        sigma, caches = self.forward_wires(s_free)
        gs = torch.zeros((B, self.n), dtype=torch.float32, device=DEVICE)
        E_tot = torch.zeros(B, dtype=torch.float32, device=DEVICE)
        traj = None
        if self.blk_pack["m"] > 0:
            nw = self.blk_pack["m"] if mode == "sq_cl" else self.blk_pack["n_blk"]
            ones_blk = torch.ones((B, nw), dtype=torch.float32, device=DEVICE)
            traj = self._eval_pack_causal(
                self.blk_pack, mode, sigma, ones_blk, scale_1d, alpha, gs, E_tot, want_traj=want_traj
            )
        if self.oth_pack["m"] > 0:
            ones_oth = torch.ones((B, self.oth_pack["m"]), dtype=torch.float32, device=DEVICE)
            self._eval_pack_causal(
                self.oth_pack, "sq_cl", sigma, ones_oth, None, 1.0, gs, E_tot, want_traj=False
            )

        for il in range(len(self.gpu_levels) - 1, -1, -1):
            pk, clv = self.gpu_levels[il], caches[il]
            if "AND" in pk:
                o, i0, i1, s0, s1 = pk["AND"]; ta, tb = clv["AND"]
                go = gs[:, o].clone(); gs[:, o] = 0.0
                gs.index_add_(1, i0, go * (0.5 * s0 * (1.0 + tb)))
                gs.index_add_(1, i1, go * (0.5 * s1 * (1.0 + ta)))
            if "MAJ" in pk:
                o, i0, i1, i2, s0, s1, s2 = pk["MAJ"]; ta, tb, tc = clv["MAJ"]
                go = gs[:, o].clone(); gs[:, o] = 0.0
                gs.index_add_(1, i0, go * (0.5 * s0 * (1.0 - tb * tc)))
                gs.index_add_(1, i1, go * (0.5 * s1 * (1.0 - ta * tc)))
                gs.index_add_(1, i2, go * (0.5 * s2 * (1.0 - ta * tb)))
            if "XOR1" in pk:
                xo, i0, xcs, _ = pk["XOR1"]
                go = gs[:, xo].clone(); gs[:, xo] = 0.0; gs.index_add_(1, i0, go * xcs.unsqueeze(0))
            if "XOR2" in pk:
                xo, i0, i1, xcs, _ = pk["XOR2"]; s0v, s1v = clv["XOR2"]
                go = gs[:, xo].clone(); gs[:, xo] = 0.0; gx = go * xcs.unsqueeze(0)
                gs.index_add_(1, i0, gx * s1v); gs.index_add_(1, i1, gx * s0v)
            if "XORK" in pk:
                xo, _, _, xm_f, xi_flat, xcs, _, G, mk = pk["XORK"]; vals = clv["XORK"]
                go = gs[:, xo].clone(); gs[:, xo] = 0.0
                vs_l = [vals[:, :, j] for j in range(mk)]
                pr = [None] * mk; pr[0] = torch.ones((B, G), dtype=torch.float32, device=DEVICE)
                for j in range(1, mk): pr[j] = pr[j - 1] * vs_l[j - 1]
                sf = [None] * mk; sf[mk - 1] = torch.ones((B, G), dtype=torch.float32, device=DEVICE)
                for j in range(mk - 2, -1, -1): sf[j] = sf[j + 1] * vs_l[j + 1]
                gx = go * xcs.unsqueeze(0)
                deriv = torch.stack([gx * pr[j] * sf[j] for j in range(mk)], dim=2) * xm_f.unsqueeze(0)
                gs.index_add_(1, xi_flat, deriv.reshape(B, -1))

        return E_tot, gs[:, self.free_t], traj


def summarize_causal_snaps(snaps: Dict[int, dict], ever: torch.Tensor, common_fail_core: Optional[torch.Tensor]) -> dict:
    """Summarizes M1 + M3 per-trajectory snaps across all / unsolved / solved / common_fail strata."""
    unsol = ~ever
    B = int(ever.numel())
    out = dict(
        n_all=B,
        n_solved=int(ever.sum().item()),
        n_unsolved=int(unsol.sum().item()),
        n_common_fail=int(common_fail_core.sum().item()) if common_fail_core is not None else 0,
        steps={},
    )
    groups = [("all", None), ("unsolved", unsol), ("solved", ever)]
    if common_fail_core is not None:
        groups.append(("common_fail", common_fail_core))

    for st in sorted(snaps.keys()):
        tr = snaps[st]
        nb = float(tr["nb"])
        row = {}
        for gname, mask in groups:
            if mask is None:
                n_g = B
                idx = slice(None)
            else:
                n_g = int(mask.sum().item())
                if n_g == 0:
                    row[gname] = None
                    continue
                idx = mask
            c6 = float(tr["cnt6"][idx].sum().item())
            h6 = float(tr["h2_sum6"][idx].sum().item())
            wb6 = float(tr["wb_sum6"][idx].sum().item())
            c3 = float(tr["cnt3"][idx].sum().item())
            h3 = float(tr["h2_sum3"][idx].sum().item())
            row[gname] = dict(
                H2_tau1e6=round(h6 / c6, 5) if c6 > 0 else None,
                frac_act6=round(c6 / (n_g * nb), 5),
                H2_tau1e3=round(h3 / c3, 5) if c3 > 0 else None,
                frac_act3=round(c3 / (n_g * nb), 5),
                wb_mean6=round(wb6 / c6, 5) if c6 > 0 else None,
                SF_mean=round(float(tr["sf_mean"][idx].mean().item()), 6),
                wire_lt015=round(float(tr["w_lt015"][idx].mean().item()), 5),
                mean_abs_z=round(float(tr["mean_abs_z"][idx].mean().item()), 5),
                frac_corner_z=round(float(tr["frac_corner_z"][idx].mean().item()), 5),
                H_spin=round(float(tr["H_spin"][idx].mean().item()), 5),
                unsat_cl_frac=round(float(tr["unsat_cl_frac"][idx].mean().item()), 5),
                unsat_cl_cnt=round(float(tr["unsat_cl_cnt"][idx].mean().item()), 3),
                flips_cum=round(float(tr["flips_cum"][idx].mean().item()), 4),
                ok_at_t=round(float(tr["ok_at_t"][idx].float().mean().item()), 5),
                ever_by_t=round(float(tr["ever_by_t"][idx].float().mean().item()), 5),
            )
        out["steps"][str(st)] = row
    return out


@torch.no_grad()
def run_epfl_causal(
    dag: FastEPFLCausalDAG,
    pol: str,
    integrator: str = "normgd",
    dt: float = DT_MAX,
    step_cap: float = 0.35,
    eta: float = 0.20,
    B: int = BATCH,
    max_steps: int = STEPS,
    seed: int = 42,
    collect_audit: bool = True,
):
    """Runs EPFL causal experiment (noERT) and returns (summary_dict, ever_mask, snaps)."""
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
    s = torch.empty((B, dag.d), dtype=torch.float32).uniform_(-0.85, 0.85, generator=gen).to(DEVICE)
    prev_neg = (s < 0.0)
    flips_cum = torch.zeros(B, dtype=torch.float32, device=DEVICE)

    ever = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    ok_s0 = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    first_step_t = torch.full((B,), -1, dtype=torch.int32, device=DEVICE)
    x_saved = torch.zeros((B, dag.n), dtype=torch.int32, device=DEVICE)
    gn_s0_t = None
    cap_hits_t = torch.zeros((), dtype=torch.float32, device=DEVICE)
    snaps = {}

    for step in range(max_steps):
        need_cadence = (step % 6 == 0 or step == max_steps - 1)
        need_snap = collect_audit and (step in AUDIT_STEPS_E) and (dag.blk_pack["n_blk"] > 0)

        ok_now = None
        unsat_frac = None
        unsat_cnt = None
        if need_snap:
            ok_now, x_cur, unsat_frac, unsat_cnt = dag.check_with_unsat(s)
            if need_cadence:
                if step == 0:
                    ok_s0 = ok_now.clone()
                newly = ok_now & (~ever)
                ever |= ok_now
                first_step_t = torch.where(newly, torch.tensor(step, dtype=torch.int32, device=DEVICE), first_step_t)
                x_saved = torch.where(newly.unsqueeze(1), x_cur, x_saved)
        elif need_cadence:
            ok_cur, x_cur = dag.check(s)
            if step == 0:
                ok_s0 = ok_cur.clone()
            newly = ok_cur & (~ever)
            ever |= ok_cur
            first_step_t = torch.where(newly, torch.tensor(step, dtype=torch.int32, device=DEVICE), first_step_t)
            x_saved = torch.where(newly.unsqueeze(1), x_cur, x_saved)

        _, ds1, tr1 = dag.eval_causal(pol, s, alpha=ALPHA, want_traj=need_snap)
        if need_snap and tr1 is not None:
            maz, fcz, hsp = compute_spin_stats(s)
            tr1["mean_abs_z"] = maz
            tr1["frac_corner_z"] = fcz
            tr1["H_spin"] = hsp
            tr1["unsat_cl_frac"] = unsat_frac
            tr1["unsat_cl_cnt"] = unsat_cnt
            tr1["flips_cum"] = flips_cum.clone()
            tr1["ok_at_t"] = ok_now.clone()
            tr1["ever_by_t"] = ever.clone()
            snaps[step] = tr1

        if integrator == "heun":
            gn1 = torch.sqrt(torch.mean(ds1 * ds1, dim=1, keepdim=True) + 1e-12)
            if step == 0:
                gn_s0_t = gn1.mean()
            raw_dt1 = step_cap / gn1
            cap_hits_t = cap_hits_t + (raw_dt1 < dt).float().mean()
            dt1 = torch.clamp(raw_dt1, max=dt)
            sm = torch.clamp(s + dt1 * ds1, -1.0, 1.0)
            _, ds2, _ = dag.eval_causal(pol, sm, alpha=ALPHA, want_traj=False)
            gn2 = torch.sqrt(torch.mean(ds2 * ds2, dim=1, keepdim=True) + 1e-12)
            dt2 = torch.minimum(dt1, step_cap / gn2)
            s = torch.clamp(s + 0.5 * dt2 * (ds1 + ds2), -1.0, 1.0)
        elif integrator == "normgd":
            gn_l2 = torch.sqrt((ds1 * ds1).sum(dim=1, keepdim=True) + 1e-16)
            if step == 0:
                gn_s0_t = gn_l2.mean()
            s = torch.clamp(s + eta * ds1 / (gn_l2 + 1e-8), -1.0, 1.0)
        else:
            raise ValueError(integrator)

        if collect_audit:
            cur_neg = (s < 0.0)
            flips_cum.add_((cur_neg != prev_neg).float().mean(dim=1))
            prev_neg = cur_neg

    # Final check at step max_steps
    if collect_audit and dag.blk_pack["n_blk"] > 0:
        ok_f, x_f, unsat_frac_f, unsat_cnt_f = dag.check_with_unsat(s)
    else:
        ok_f, x_f = dag.check(s)
        unsat_frac_f = unsat_cnt_f = None
    newly_f = ok_f & (~ever)
    ever |= ok_f
    first_step_t = torch.where(newly_f, torch.tensor(max_steps, dtype=torch.int32, device=DEVICE), first_step_t)
    x_saved = torch.where(newly_f.unsqueeze(1), x_f, x_saved)

    if collect_audit and dag.blk_pack["n_blk"] > 0:
        _, _, tr_f = dag.eval_causal(pol, s, alpha=ALPHA, want_traj=True)
        if tr_f is not None:
            maz, fcz, hsp = compute_spin_stats(s)
            tr_f["mean_abs_z"] = maz
            tr_f["frac_corner_z"] = fcz
            tr_f["H_spin"] = hsp
            tr_f["unsat_cl_frac"] = unsat_frac_f
            tr_f["unsat_cl_cnt"] = unsat_cnt_f
            tr_f["flips_cum"] = flips_cum.clone()
            tr_f["ok_at_t"] = ok_f.clone()
            tr_f["ever_by_t"] = ever.clone()
            snaps[max_steps] = tr_f

    sc.sync_device()
    gpu_ms = 1000.0 * (time.perf_counter() - t0)
    hits = int(ever.sum().item())
    hits_s0 = int(ok_s0.sum().item())
    hits_grad = int((ever & (~ok_s0)).sum().item())
    first_step = -1
    if hits > 0:
        first_step = int(first_step_t[ever].min().item())
        idx0 = int(torch.nonzero(ever, as_tuple=False)[0].item())
        assert sc.verify_cnf(dag.orig_clauses, x_saved[idx0].cpu().numpy()), "EPFL CAUSAL CPU VERIFY FAILED!"
    meta = dict(
        hit_rate=hits / B, hits_total=hits, hits_s0=hits_s0, hits_grad=hits_grad,
        first_step=first_step, gpu_ms=round(gpu_ms, 1),
        gn_s0=round(float(gn_s0_t.item()), 6),
        cap_frac=round(float(cap_hits_t.item()) / max_steps, 4) if integrator == "heun" else 0.0,
    )
    return meta, ever, snaps


# ---------------------------------------------------------------------------
# 4. Exact Finite-Difference & Identity Self-Tests for M2
# ---------------------------------------------------------------------------
@torch.no_grad()
def selftest_k4_m2(orbits):
    named = sc._build_named_k4_preds(orbits)
    base = sc.generate_k4_circuit_base(700)
    dag = sc.FastK4BlockDAG(base)
    orig_cl, rem_cl, b_cidxs, wA, wB = sc.instantiate_k4_blocks(base, named["Pred-Min"])
    dag.load_blocks(orig_cl, rem_cl, b_cidxs, wA, wB)

    gen = torch.Generator(device="cpu"); gen.manual_seed(123)
    s0 = torch.empty((4, dag.d), dtype=torch.float32).uniform_(-0.7, 0.7, generator=gen).to(DEVICE)
    _, g_agg = eval_k4_m2(dag, s0, "sq_agg")
    _, g_rew = eval_k4_m2(dag, s0, "reweight")
    _, g_ent = eval_k4_m2(dag, s0, "entropic")
    _, g_reg = eval_k4_m2(dag, s0, "reg_090")

    # 1. Exact algebraic decomposition: g_rew + g_ent - g_agg == g_reg
    id_err = float((g_rew + g_ent - g_agg - g_reg).norm() / (g_reg.norm() + 1e-12))
    assert id_err < 1e-5, f"K4 M2 identity failed: {id_err}"

    # 2. Central finite differences on sq_agg, reg_090, and stop-gradient reweight / entropic
    eps = 1e-3
    def _block_S2_and_w(s_in):
        sigma, _ = dag.forward_wires(s_in)
        hb = sigma[:, dag.blk_vars]
        pp, pn = 0.5 * (1.0 + hb), 0.5 * (1.0 - hb)
        q01 = torch.stack([pp[:, :, 0]*pp[:, :, 1], pp[:, :, 0]*pn[:, :, 1], pn[:, :, 0]*pp[:, :, 1], pn[:, :, 0]*pn[:, :, 1]], dim=2)
        q23 = torch.stack([pp[:, :, 2]*pp[:, :, 3], pp[:, :, 2]*pn[:, :, 3], pn[:, :, 2]*pp[:, :, 3], pn[:, :, 2]*pn[:, :, 3]], dim=2)
        KF = (q01.unsqueeze(3) * q23.unsqueeze(2)) * dag.M16
        S_b = KF.sum(dim=(2, 3))
        K2_b = (KF * KF).sum(dim=(2, 3))
        S2_b = S_b * S_b
        r_b = torch.where(S2_b > 1e-12, K2_b / torch.clamp(S2_b, min=1e-12), torch.ones_like(S_b))
        w_b = ALPHA + (1.0 - ALPHA) * float(dag.m_per_blk) * r_b
        return S2_b, w_b

    S2_0, w_0 = _block_S2_and_w(s0)
    fd_agg = torch.zeros_like(s0)
    fd_rew = torch.zeros_like(s0)
    fd_ent = torch.zeros_like(s0)
    fd_reg = torch.zeros_like(s0)
    for j in range(dag.d):
        sp = s0.clone(); sp[:, j] += eps
        sm = s0.clone(); sm[:, j] -= eps
        S2_p, w_p = _block_S2_and_w(sp)
        S2_m, w_m = _block_S2_and_w(sm)
        fd_agg[:, j] = -((S2_p - S2_m).sum(dim=1)) / (2.0 * eps)
        fd_rew[:, j] = -((w_0 * (S2_p - S2_m)).sum(dim=1)) / (2.0 * eps)
        fd_ent[:, j] = -(((S2_p - S2_m) + S2_0 * (w_p - w_m)).sum(dim=1)) / (2.0 * eps)
        fd_reg[:, j] = -(((w_p * S2_p) - (w_m * S2_m)).sum(dim=1)) / (2.0 * eps)

    errs = {
        "id_err": round(id_err, 8),
        "sq_agg": round(float((g_agg - fd_agg).norm() / (fd_agg.norm() + 1e-12)), 6),
        "reweight": round(float((g_rew - fd_rew).norm() / (fd_rew.norm() + 1e-12)), 6),
        "entropic": round(float((g_ent - fd_ent).norm() / (fd_ent.norm() + 1e-12)), 6),
        "reg_090": round(float((g_reg - fd_reg).norm() / (fd_reg.norm() + 1e-12)), 6),
    }
    emit("SELFTEST_K4_M2", **errs)
    for k, v in errs.items():
        if k != "id_err":
            assert v < 5e-3, f"K4 M2 FD failed for {k}: {v}"


@torch.no_grad()
def selftest_epfl_m2(label: str, dag: FastEPFLCausalDAG):
    gen = torch.Generator(device="cpu"); gen.manual_seed(456)
    s0 = torch.empty((4, dag.d), dtype=torch.float32).uniform_(-0.7, 0.7, generator=gen).to(DEVICE)
    _, g_agg, _ = dag.eval_causal("sq_agg", s0)
    _, g_rew, _ = dag.eval_causal("reweight", s0)
    _, g_ent, _ = dag.eval_causal("entropic", s0)
    _, g_reg, _ = dag.eval_causal("reg_090", s0)

    id_err = float((g_rew + g_ent - g_agg - g_reg).norm() / (g_reg.norm() + 1e-12))
    assert id_err < 1e-5, f"EPFL M2 identity failed: {id_err}"

    eps = 1e-3
    def _epfl_parts(s_in):
        sigma, _ = dag.forward_wires(s_in)
        pk = dag.blk_pack
        factors = 1.0 + pk["cs"].unsqueeze(0) * sigma[:, pk["cv"]]
        K = pk["csc"].unsqueeze(0) * factors.prod(dim=2)
        S_b = torch.mm(K, pk["blk_mat"])
        K2_b = torch.mm(K * K, pk["blk_mat"])
        S2_b = S_b * S_b
        r_b = torch.where(S2_b > 1e-12, K2_b / torch.clamp(S2_b, min=1e-12), torch.ones_like(S_b))
        w_b = ALPHA + (1.0 - ALPHA) * dag.blk_m_t.unsqueeze(0) * r_b
        E_oth = torch.zeros(s_in.shape[0], dtype=torch.float32, device=DEVICE)
        if dag.oth_pack["m"] > 0:
            opk = dag.oth_pack
            ofac = 1.0 + opk["cs"].unsqueeze(0) * sigma[:, opk["cv"]]
            oK = opk["csc"].unsqueeze(0) * ofac.prod(dim=2)
            E_oth = (oK * oK).sum(dim=1)
        return S2_b, w_b, E_oth

    S2_0, w_0, _ = _epfl_parts(s0)
    fd_agg = torch.zeros_like(s0)
    fd_rew = torch.zeros_like(s0)
    fd_ent = torch.zeros_like(s0)
    fd_reg = torch.zeros_like(s0)
    for j in range(dag.d):
        sp = s0.clone(); sp[:, j] += eps
        sm = s0.clone(); sm[:, j] -= eps
        S2_p, w_p, Eo_p = _epfl_parts(sp)
        S2_m, w_m, Eo_m = _epfl_parts(sm)
        dEo = Eo_p - Eo_m
        fd_agg[:, j] = -((S2_p - S2_m).sum(dim=1) + dEo) / (2.0 * eps)
        fd_rew[:, j] = -((w_0 * (S2_p - S2_m)).sum(dim=1) + dEo) / (2.0 * eps)
        fd_ent[:, j] = -(((S2_p - S2_m) + S2_0 * (w_p - w_m)).sum(dim=1) + dEo) / (2.0 * eps)
        fd_reg[:, j] = -(((w_p * S2_p) - (w_m * S2_m)).sum(dim=1) + dEo) / (2.0 * eps)

    errs = {
        "label": label,
        "id_err": round(id_err, 8),
        "sq_agg": round(float((g_agg - fd_agg).norm() / (fd_agg.norm() + 1e-12)), 6),
        "reweight": round(float((g_rew - fd_rew).norm() / (fd_rew.norm() + 1e-12)), 6),
        "entropic": round(float((g_ent - fd_ent).norm() / (fd_ent.norm() + 1e-12)), 6),
        "reg_090": round(float((g_reg - fd_reg).norm() / (fd_reg.norm() + 1e-12)), 6),
    }
    emit("SELFTEST_EPFL_M2", **errs)
    for k in ("sq_agg", "reweight", "entropic", "reg_090"):
        assert errs[k] < 5e-3, f"EPFL M2 FD failed for {k}: {errs[k]}"


# ---------------------------------------------------------------------------
# 5. Main Runner
# ---------------------------------------------------------------------------
def build_epfl_dag_cached(sp: dict, sd_seed: int):
    path = os.path.join(EPFL_REPO, sp["rel_path"])
    inputs, outputs, gates = sc.parse_blif_safe(path)
    sel_out = outputs if sp["out_indices"] is None else [outputs[i] for i in sp["out_indices"]]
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
    if sp["fix_in"] > 0:
        for nm in sel_in[:sp["fix_in"]]:
            v = var_of[nm]
            clauses.append([v] if in_dict[nm] == 1 else [-v])
    ok, lv, fv, cm, rem, _ = sc.compile_geo_elim_v2(nv, clauses, K_lin=sc.K_LIN_V2, tau_J=-2.5)
    assert ok
    canon_blks = sc.extract_all_canonical_blocks(rem, max_k=7)
    dag = FastEPFLCausalDAG(nv, clauses, lv, fv, cm, rem, canon_blks)
    return dag, len(canon_blks)


def run_epfl_stage(
    stage_name: str,
    dags_cache: dict,
    policies: List[str],
    integrator: str,
    eta: float = 0.20,
    dt: float = DT_MAX,
    collect_audit: bool = True,
    results: dict = None,
    res_key: str = "",
):
    t_stage = time.perf_counter()
    core_for_cf = ("sq_cl", "m_sq_cl", "sq_agg", "reg_090")
    for spec in EPFL_REP6:
        t_c = time.perf_counter()
        for idx, sd_seed in enumerate(EPFL_SEEDS):
            dag, n_blks = dags_cache[(spec["name"], sd_seed)]
            metas = {}
            evers = {}
            snaps_by_pol = {}
            for pol in policies:
                meta, ever, snaps = run_epfl_causal(
                    dag, pol, integrator=integrator, dt=dt, eta=eta,
                    seed=42 + idx, collect_audit=collect_audit,
                )
                metas[pol] = meta
                evers[pol] = ever
                snaps_by_pol[pol] = snaps

            cf_core = None
            cf_all = None
            if collect_audit and all(p in evers for p in core_for_cf):
                cf_core = torch.ones(BATCH, dtype=torch.bool, device=DEVICE)
                for p in core_for_cf:
                    cf_core &= (~evers[p])
                cf_all = torch.ones(BATCH, dtype=torch.bool, device=DEVICE)
                for p in policies:
                    cf_all &= (~evers[p])

            for pol in policies:
                row = dict(
                    circuit=spec["name"], pred=spec["pred"], instance=idx, seed=sd_seed,
                    d_free=dag.d, n_blks=n_blks, m_oth=dag.oth_pack["m"],
                    integrator=integrator, eta=eta if integrator == "normgd" else None,
                    dt=dt if integrator == "heun" else None,
                    policy=pol, **metas[pol],
                )
                if collect_audit and snaps_by_pol[pol]:
                    row["audit"] = summarize_causal_snaps(snaps_by_pol[pol], evers[pol], cf_core)
                    if cf_all is not None:
                        row["n_common_fail_all"] = int(cf_all.sum().item())
                results[res_key].append(row)

            # Free GPU refs promptly
            del evers, snaps_by_pol
        emit("EPFL_STAGE_CIRC_DONE", stage=stage_name, circuit=spec["name"], sec=round(time.perf_counter() - t_c, 2))
        save_ckpt(results, f"{stage_name}_{spec['name']}")
    emit("STAGE_DONE", stage=stage_name, sec=round(time.perf_counter() - t_stage, 2))


def main():
    t_global = time.perf_counter()
    torch.manual_seed(2026)
    np.random.seed(2026)

    results = dict(
        env=dict(
            gpu=GPU_NAME, device=str(DEVICE), torch=torch.__version__,
            cuda=torch.version.cuda if torch.cuda.is_available() else None,
            batch=BATCH, steps=STEPS, alpha=ALPHA, out_json=OUT_JSON,
        ),
        e1a_epfl30_normgd020=[],
        e2_b4_50orbits_m2=[],
        e1b_epfl30_heun_noert=[],
        e1c_epfl30_normgd035=[],
    )
    emit("ENV_E", **results["env"])

    # 1. Compute B_4 orbits & self-test K4 M2
    orbits = sc.compute_b4_orbits_4_10()
    selftest_k4_m2(orbits)

    # 2. Ensure EPFL repo & build 30 EPFL LUT-6 DAGs once
    if not os.path.exists(EPFL_REPO):
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/lsils/benchmarks.git", EPFL_REPO], check=True)
    dags_epfl = {}
    for spec in EPFL_REP6:
        for sd_seed in EPFL_SEEDS:
            dags_epfl[(spec["name"], sd_seed)] = build_epfl_dag_cached(spec, sd_seed)
    selftest_epfl_m2(EPFL_REP6[0]["name"], dags_epfl[(EPFL_REP6[0]["name"], EPFL_SEEDS[0])][0])

    # 3. Stage E1a: 30 EPFL LUT-6, NormGD eta=0.20 (noERT), 6 policies + M1/M3
    run_epfl_stage(
        "e1a_epfl30_normgd020", dags_epfl,
        policies=["sq_cl", "m_sq_cl", "sq_agg", "reweight", "entropic", "reg_090"],
        integrator="normgd", eta=0.20, collect_audit=True,
        results=results, res_key="e1a_epfl30_normgd020",
    )

    # 4. Stage E2: ALL 50 B_4 orbits x 3 seeds = 150 circuits (M2 ablation, Heun + NormGD)
    t_e2 = time.perf_counter()
    orbit_bases = {sd_seed: sc.generate_k4_circuit_base(sd_seed) for sd_seed in ORBIT_SEEDS}
    orbit_dags = {sd_seed: sc.FastK4BlockDAG(orbit_bases[sd_seed]) for sd_seed in ORBIT_SEEDS}
    for o_idx, orb in enumerate(orbits):
        pred = (orb["S_vecs"], orb["F_vecs"])
        for idx, sd_seed in enumerate(ORBIT_SEEDS):
            dag = orbit_dags[sd_seed]
            orig_cl, rem_cl, b_cidxs, wA, wB = sc.instantiate_k4_blocks(orbit_bases[sd_seed], pred)
            dag.load_blocks(orig_cl, rem_cl, b_cidxs, wA, wB)

            for mname in ("sq_agg", "reweight", "reweight_mn", "entropic", "reg_090"):
                r = run_k4_m2(dag, mname, integrator="heun", dt=DT_MAX, step_cap=0.35, seed=42 + idx)
                results["e2_b4_50orbits_m2"].append(dict(
                    orbit_id=orb["orbit_id"], cls=orb["cls"], orbit_size=orb["orbit_size"],
                    instance=idx, seed=sd_seed, integrator="heun", mode=mname, **r,
                ))
            for mname in ("sq_agg", "reweight", "entropic", "reg_090"):
                r = run_k4_m2(dag, mname, integrator="normgd", eta=0.20, seed=42 + idx)
                results["e2_b4_50orbits_m2"].append(dict(
                    orbit_id=orb["orbit_id"], cls=orb["cls"], orbit_size=orb["orbit_size"],
                    instance=idx, seed=sd_seed, integrator="normgd", mode=mname, **r,
                ))
        if (o_idx + 1) % 10 == 0:
            emit("E2_ORBITS_PROGRESS", done=o_idx + 1, total=len(orbits), sec=round(time.perf_counter() - t_e2, 2))
            save_ckpt(results, f"e2_orbits_{o_idx+1}")
    emit("STAGE_DONE", stage="e2_b4_50orbits_m2", sec=round(time.perf_counter() - t_e2, 2))
    save_ckpt(results, "e2_complete")

    # 5. Stage E1b: 30 EPFL LUT-6, Heun dt=0.12 (noERT), 7 policies + M1/M3
    run_epfl_stage(
        "e1b_epfl30_heun_noert", dags_epfl,
        policies=["sq_cl", "m_sq_cl", "sq_agg", "reweight", "reweight_mn", "entropic", "reg_090"],
        integrator="heun", dt=DT_MAX, collect_audit=True,
        results=results, res_key="e1b_epfl30_heun_noert",
    )

    # 6. Stage E1c: 30 EPFL LUT-6, NormGD eta=0.35 (noERT), 4 M2 policies
    run_epfl_stage(
        "e1c_epfl30_normgd035", dags_epfl,
        policies=["sq_agg", "reweight", "entropic", "reg_090"],
        integrator="normgd", eta=0.35, collect_audit=False,
        results=results, res_key="e1c_epfl30_normgd035",
    )

    save_ckpt(results, "session_e_final")
    emit("SESSION_E_COMPLETE", total_sec=round(time.perf_counter() - t_global, 2), out_json=OUT_JSON)


if __name__ == "__main__":
    main()
