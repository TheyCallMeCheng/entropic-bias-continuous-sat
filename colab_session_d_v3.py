#!/usr/bin/env python3
"""
COLAB T4 SESSION D — V3 Peer-Review Validation Experiments (M5, M2, M1, M6).

Addresses all four high-value empirical requests from Peer Review #2 cleanly on CUDA T4:

  Part D1 — Out-of-Sample Validation of alpha = 0.90 WITHOUT Retuning (M5):
    Energy: E_reg_090 = 0.90 * E_sq_agg + 0.10 * m_b * E_sq_cl  (= m_b * E_0.90, exact E_sq_agg scale at h=0)
            plus E_reg_090_gnorm (scaled by single global constant to match ||grad E_sq_agg||_rms at t=0).
    - D1b: ALL 50 B_4 symmetry orbits x 3 seeds (150 circuits = 100% of 8,008 (k=4,|F|=10) predicates)
    - D1a: ALL 55 EPFL instances (11 Exp 3 configs x 5 seeds, exact Exp 3 protocol)

  Part D2 — Per-Step Normalized Gradient Descent + Learning-Rate Sweeps (M2):
    - D2a: Normalized GD z_{t+1} = clamp(z_t - eta * grad / (||grad||_2 + 1e-8), -1, 1)
           across eta in {0.05, 0.10, 0.20, 0.40, 0.70} (globally fixed weights a_c == 1.0):
           20 synthetic Exp 2 instances (exact seeds 700..704) + 30 EPFL LUT-6 instances.
    - D2b: Unnormalized Heun LR sweep dt_max in {0.06, 0.12, 0.25, 0.50, 1.00}
           (step cap scaled proportionally 0.35 * dt_max / 0.12, globally fixed weights a_c == 1.0):
           20 synthetic Exp 2 instances (seeds 700..704) + 30 EPFL LUT-6 instances.

  Part D3 — Reverse-Causality-Free Rényi-2 Entropy Audit + Exp 2 Bridge (M1, M6):
    Tracks H_2(p)/ln(m_b) at steps {0, 20, 40, 60, 80, 100, 120} separately for:
      - ALL trajectories
      - UNSOLVED trajectories ONLY (never hit SAT across all 120 steps)
      - SOLVED trajectories ONLY
    with explicit thresholds tau = 1e-6 and tau = 1e-3, reporting exact active-block fraction,
    per-block equal-weight average at t=120, mean S_F, and wire collapse |h|<0.15, under BOTH
    Heun (dt=0.12) and Normalized GD (eta=0.20) on 20 synthetic (seeds 700..704) + 30 EPFL instances.

Checkpoints incremental JSON after EVERY sub-stage to OUT_JSON.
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

DEVICE = sc.DEVICE
GPU_NAME = sc.GPU_NAME
BATCH = sc.BATCH
STEPS = sc.STEPS
DT_MAX = sc.DT_MAX
K_LIN_V2 = sc.K_LIN_V2
EPFL_REPO = sc.EPFL_REPO
OUT_JSON = os.environ.get("EXP5_OUT_JSON", "/tmp/risultati_exp5_v3.json")

print(f"BOOT_SESSION_D | Device: {DEVICE} ({GPU_NAME}) | PyTorch: {torch.__version__} | OUT: {OUT_JSON}", flush=True)


def emit(event, **values):
    print(event, json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


def save_ckpt(results: dict, tag: str):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, separators=(",", ":"))
    os.replace(tmp, OUT_JSON)
    emit("CKPT_SAVED", tag=tag, path=OUT_JSON, bytes=os.path.getsize(OUT_JSON))


# Exact all 11 EPFL specs (verbatim from Exp 3 / prereg_exp2_exp3.json)
EPFL_ALL11 = [
    dict(name="epfl_square_sz_o0_12",    rel_path="best_results/size/square_size_2026.blif",      out_indices=list(range(0, 12)), fix_in=0, pred="POS"),
    dict(name="epfl_square_sz_o0_13_f3", rel_path="best_results/size/square_size_2026.blif",      out_indices=list(range(0, 13)), fix_in=3, pred="POS"),
    dict(name="epfl_square_dp_o0_11",    rel_path="best_results/depth/square_depth_2026.blif",    out_indices=list(range(0, 11)), fix_in=0, pred="POS"),
    dict(name="epfl_mult_dp_o0_6",       rel_path="best_results/depth/multiplier_depth_2026.blif",out_indices=list(range(0, 6)),  fix_in=0, pred="POS"),
    dict(name="epfl_adder_dp_o0_12",     rel_path="best_results/depth/adder_depth_2026.blif",     out_indices=list(range(0, 12)), fix_in=0, pred="POS"),
    dict(name="epfl_int2float_dp_all",   rel_path="best_results/depth/int2float_depth_2026.blif", out_indices=None,               fix_in=0, pred="POS"),
    dict(name="epfl_adder_sz_o0_14",     rel_path="best_results/size/adder_size_2022.blif",       out_indices=list(range(0, 14)), fix_in=0, pred="TIE"),
    dict(name="epfl_cavlc_sz_o5_11",     rel_path="best_results/size/cavlc_size_2026.blif",       out_indices=list(range(5, 11)), fix_in=0, pred="NEG"),
    dict(name="epfl_i2c_sz_o80_92",      rel_path="best_results/size/i2c_size_2026.blif",         out_indices=list(range(80, 92)),fix_in=0, pred="NEG"),
    dict(name="epfl_mult_aig_o0_8",      rel_path="arithmetic/multiplier.blif",                   out_indices=list(range(0, 8)),  fix_in=0, pred="AIG"),
    dict(name="epfl_square_aig_o0_16",   rel_path="arithmetic/square.blif",                       out_indices=list(range(0, 16)), fix_in=0, pred="AIG"),
]
EPFL_REP6_NAMES = {
    "epfl_square_sz_o0_12", "epfl_mult_dp_o0_6", "epfl_adder_dp_o0_12",
    "epfl_int2float_dp_all", "epfl_cavlc_sz_o5_11", "epfl_i2c_sz_o80_92",
}
EXP2_SEEDS = [700, 701, 702, 703, 704]
EPFL_SEEDS = [100, 101, 102, 103, 104]
ORBIT_SEEDS = [100, 101, 102]
NORMGD_ETAS = [0.05, 0.10, 0.20, 0.40, 0.70]
HEUN_DTS = [0.06, 0.12, 0.25, 0.50, 1.00]
AUDIT_STEPS = (0, 20, 40, 60, 80, 100, 120)


# ---------------------------------------------------------------------------
# 1. Extended K4 Evaluator (Per-Trajectory Rényi-2 + Normalized GD + Heun)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_k4_with_traj_stats(dag: sc.FastK4BlockDAG, s_free, c_cl: float, c_agg: float, c_lin: float, want_traj: bool = False):
    """Wraps FastK4BlockDAG.eval_mode and optionally returns exact per-trajectory Rényi-2 stats."""
    E_tot, ds, sigma, _ = dag.eval_mode(s_free, c_cl, c_agg, c_lin, compute_renyi=False)
    if not want_traj:
        return E_tot, ds, None
    hb = sigma[:, dag.blk_vars]  # (B, nb, 4)
    p_pos = 0.5 * (1.0 + hb)
    p_neg = 0.5 * (1.0 - hb)
    p0_p, p1_p, p2_p, p3_p = p_pos[:, :, 0], p_pos[:, :, 1], p_pos[:, :, 2], p_pos[:, :, 3]
    p0_n, p1_n, p2_n, p3_n = p_neg[:, :, 0], p_neg[:, :, 1], p_neg[:, :, 2], p_neg[:, :, 3]
    q01 = torch.stack([p0_p * p1_p, p0_p * p1_n, p0_n * p1_p, p0_n * p1_n], dim=2)
    q23 = torch.stack([p2_p * p3_p, p2_p * p3_n, p2_n * p3_p, p2_n * p3_n], dim=2)
    KF = (q01.unsqueeze(3) * q23.unsqueeze(2)) * dag.M16
    S_b = KF.sum(dim=(2, 3))                  # (B, nb)
    K2_b = (KF * KF).sum(dim=(2, 3))          # (B, nb)
    C_p = K2_b / torch.clamp(S_b * S_b, min=1e-18)
    H2n = -torch.log(torch.clamp(C_p, min=1e-12)) / math.log(float(dag.m_per_blk))
    act6 = S_b > 1e-6
    act3 = S_b > 1e-3
    w_all = torch.cat([dag.wA_t, dag.wB_t])
    w_lt015 = (sigma[:, w_all].abs() < 0.15).float().mean(dim=1)
    traj = dict(
        h2_sum6=(H2n * act6.float()).sum(dim=1),
        cnt6=act6.float().sum(dim=1),
        h2_sum3=(H2n * act3.float()).sum(dim=1),
        cnt3=act3.float().sum(dim=1),
        sf_mean=S_b.mean(dim=1),
        w_lt015=w_lt015,
        nb=dag.n_blk,
        H2n_mat=H2n,   # only kept for final step if needed
        act6_mat=act6,
    )
    return E_tot, ds, traj


def summarize_traj_audit(snaps: Dict[int, dict], ever: torch.Tensor) -> dict:
    """Computes exact stratified Rényi-2 audit for all / unsolved / solved trajectories."""
    unsol = ~ever
    B = int(ever.numel())
    n_sol = int(ever.sum().item())
    n_unsol = int(unsol.sum().item())
    out = dict(n_all=B, n_solved=n_sol, n_unsolved=n_unsol, steps={})
    for st in sorted(snaps.keys()):
        tr = snaps[st]
        nb = float(tr["nb"])
        row = {}
        for grp_name, mask in (("all", None), ("unsolved", unsol), ("solved", ever)):
            if mask is None:
                n_g = B
                c6 = float(tr["cnt6"].sum().item())
                h6 = float(tr["h2_sum6"].sum().item())
                c3 = float(tr["cnt3"].sum().item())
                h3 = float(tr["h2_sum3"].sum().item())
                sf = float(tr["sf_mean"].mean().item())
                wl = float(tr["w_lt015"].mean().item())
            else:
                n_g = int(mask.sum().item())
                if n_g == 0:
                    row[grp_name] = None
                    continue
                c6 = float(tr["cnt6"][mask].sum().item())
                h6 = float(tr["h2_sum6"][mask].sum().item())
                c3 = float(tr["cnt3"][mask].sum().item())
                h3 = float(tr["h2_sum3"][mask].sum().item())
                sf = float(tr["sf_mean"][mask].mean().item())
                wl = float(tr["w_lt015"][mask].mean().item())
            d_g = dict(
                H2_tau1e6=round(h6 / c6, 5) if c6 > 0 else None,
                frac_act6=round(c6 / (n_g * nb), 5),
                H2_tau1e3=round(h3 / c3, 5) if c3 > 0 else None,
                frac_act3=round(c3 / (n_g * nb), 5),
                SF_mean=round(sf, 6),
                wire_lt015=round(wl, 5),
            )
            # Per-block equal-weight mean at final step (verifies no weighting artifact)
            if "H2n_mat" in tr and tr["H2n_mat"] is not None:
                H_m = tr["H2n_mat"] if mask is None else tr["H2n_mat"][mask]
                A_m = tr["act6_mat"] if mask is None else tr["act6_mat"][mask]
                blk_cnt = A_m.float().sum(dim=0)
                blk_ok = blk_cnt > 0
                if blk_ok.any():
                    blk_means = (H_m * A_m.float()).sum(dim=0)[blk_ok] / blk_cnt[blk_ok]
                    d_g["H2_eqblk_tau1e6"] = round(float(blk_means.mean().item()), 5)
            row[grp_name] = d_g
        out["steps"][str(st)] = row
    return out


@torch.no_grad()
def run_k4_integrator(
    dag: sc.FastK4BlockDAG,
    c_cl: float, c_agg: float, c_lin: float,
    integrator: str = "heun",
    dt: float = DT_MAX,
    step_cap: float = 0.35,
    eta: float = 0.20,
    B: int = BATCH,
    max_steps: int = STEPS,
    seed: int = 42,
    audit_renyi: bool = False,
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
    snaps = {}

    for step in range(max_steps):
        if step % 6 == 0 or step == max_steps - 1:
            ok, x_cur = dag.check(s)
            if step == 0:
                ok_s0 = ok.clone()
            newly = ok & (~ever)
            ever |= ok
            first_step_t = torch.where(newly, torch.tensor(step, dtype=torch.int32, device=DEVICE), first_step_t)
            x_saved = torch.where(newly.unsqueeze(1), x_cur, x_saved)

        want_tr = audit_renyi and (step in AUDIT_STEPS)
        _, ds1, tr1 = eval_k4_with_traj_stats(dag, s, c_cl, c_agg, c_lin, want_traj=want_tr)
        if want_tr:
            tr1["H2n_mat"] = None; tr1["act6_mat"] = None
            snaps[step] = tr1

        if integrator == "heun":
            gn1 = torch.sqrt(torch.mean(ds1 * ds1, dim=1, keepdim=True) + 1e-12)
            if step == 0:
                gn_s0_t = gn1.mean()
            raw_dt1 = step_cap / gn1
            cap_hits_t = cap_hits_t + (raw_dt1 < dt).float().mean()
            dt1 = torch.clamp(raw_dt1, max=dt)
            sm = torch.clamp(s + dt1 * ds1, -1.0, 1.0)
            _, ds2, _ = eval_k4_with_traj_stats(dag, sm, c_cl, c_agg, c_lin, want_traj=False)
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

    # Final check at step max_steps
    ok_f, x_f = dag.check(s)
    newly_f = ok_f & (~ever)
    ever |= ok_f
    first_step_t = torch.where(newly_f, torch.tensor(max_steps, dtype=torch.int32, device=DEVICE), first_step_t)
    x_saved = torch.where(newly_f.unsqueeze(1), x_f, x_saved)

    if audit_renyi:
        _, _, tr_f = eval_k4_with_traj_stats(dag, s, c_cl, c_agg, c_lin, want_traj=True)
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
        assert sc.verify_cnf(dag.orig_clauses, x_saved[idx0].cpu().numpy()), "K4 CPU VERIFY FAILED!"
    res = dict(
        hit_rate=hits / B, hits_total=hits, hits_s0=hits_s0, hits_grad=hits_grad,
        first_step=first_step, gpu_ms=round(gpu_ms, 1),
        gn_s0=round(float(gn_s0_t.item()), 6),
        cap_frac=round(float(cap_hits_t.item()) / max_steps, 4) if integrator == "heun" else 0.0,
    )
    if audit_renyi:
        res["audit"] = summarize_traj_audit(snaps, ever)
    return res


# ---------------------------------------------------------------------------
# 2. Extended EPFL Engine (supports reg_090 + per-trajectory Rényi-2 + NormGD)
# ---------------------------------------------------------------------------
class FastEPFLV3DAG(sc.FastEPFLMechanismsDAG):
    """Extends FastEPFLMechanismsDAG with reg_alpha (m_b * E_alpha) and per-trajectory Rényi-2 audit."""

    @torch.no_grad()
    def _eval_pack_v3(self, pk, mode: str, sigma, a_slice, scale_1d, alpha: float,
                      scale_global: float, gs, E_tot, v_sq_out, want_traj: bool = False, keep_mat: bool = False):
        m = pk["m"]
        if m == 0:
            return None
        B = sigma.shape[0]; k = pk["k"]
        factors = 1.0 + pk["cs"].unsqueeze(0) * sigma[:, pk["cv"]]
        K = pk["csc"].unsqueeze(0) * factors.prod(dim=2)

        traj = None
        if want_traj and pk["n_blk"] > 0:
            S_b_r = torch.mm(K, pk["blk_mat"])
            K2_b = torch.mm(K * K, pk["blk_mat"])
            C_p = K2_b / torch.clamp(S_b_r * S_b_r, min=1e-18)
            H2n = -torch.log(torch.clamp(C_p, min=1e-12)) / self.blk_log_m_t.unsqueeze(0)
            act6 = S_b_r > 1e-6
            act3 = S_b_r > 1e-3
            w_lt015 = (sigma[:, self.w_blk_t].abs() < 0.15).float().mean(dim=1) if self.w_blk_t is not None else torch.zeros(B, device=DEVICE)
            traj = dict(
                h2_sum6=(H2n * act6.float()).sum(dim=1),
                cnt6=act6.float().sum(dim=1),
                h2_sum3=(H2n * act3.float()).sum(dim=1),
                cnt3=act3.float().sum(dim=1),
                sf_mean=S_b_r.mean(dim=1),
                w_lt015=w_lt015,
                nb=pk["n_blk"],
                H2n_mat=H2n if keep_mat else None,
                act6_mat=act6 if keep_mat else None,
            )

        if mode == "sq_cl":
            w_eff = a_slice if scale_1d is None else (a_slice * scale_1d.unsqueeze(0))
            if scale_global != 1.0:
                w_eff = w_eff * scale_global
            K2 = K * K
            E_tot.add_((w_eff * K2).sum(dim=1))
            if v_sq_out is not None:
                v_sq_out.append(K2)
            bw = -2.0 * pk["csc"].unsqueeze(0) * w_eff * K
        elif mode == "reg_alpha":
            # E = scale_global * [ alpha * sum_b S_b^2 + (1-alpha) * sum_{b,v} m_b K_{b,v}^2 ]
            c2b = pk["c2b"]
            S_b = torch.mm(K, pk["blk_mat"])
            K2 = K * K
            E_blk = alpha * (S_b * S_b).sum(dim=1) + (1.0 - alpha) * (self.cl_m_t.unsqueeze(0) * K2).sum(dim=1)
            E_tot.add_(E_blk, alpha=scale_global)
            bw = (-2.0 * scale_global) * pk["csc"].unsqueeze(0) * (
                alpha * S_b[:, c2b] + (1.0 - alpha) * self.cl_m_t.unsqueeze(0) * K
            )
        else:
            c2b = pk["c2b"]
            S_b = torch.mm(K, pk["blk_mat"])
            w_eff = a_slice if scale_1d is None else (a_slice * scale_1d.unsqueeze(0))
            if scale_global != 1.0:
                w_eff = w_eff * scale_global
            if mode == "sq_agg":
                S2 = S_b * S_b
                E_tot.add_((w_eff * S2).sum(dim=1))
                bw = -2.0 * pk["csc"].unsqueeze(0) * (w_eff * S_b)[:, c2b]
            elif mode == "lin_agg":
                E_tot.add_((w_eff * S_b).sum(dim=1))
                bw = -1.0 * pk["csc"].unsqueeze(0) * w_eff[:, c2b]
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

    def parse_policy_v3(self, pol: str):
        use_ert = not pol.endswith("_noert")
        base = pol[:-6] if not use_ert else pol
        if base == "sq_cl":         return "sq_cl",     None,        1.0,  use_ert
        if base == "m_sq_cl":       return "sq_cl",     self.cl_m_t, 1.0,  use_ert
        if base == "sq_agg":        return "sq_agg",    None,        1.0,  use_ert
        if base == "lin_agg":       return "lin_agg",   None,        1.0,  use_ert
        if base == "reg_090":       return "reg_alpha", None,        0.90, use_ert
        if base == "reg_090_gnorm": return "reg_alpha", None,        0.90, use_ert
        raise ValueError(pol)

    @torch.no_grad()
    def eval_policy_v3(self, pol: str, s_free, a_oth, scale_global: float = 1.0, want_traj: bool = False, keep_mat: bool = False):
        B = s_free.shape[0]
        mode, scale_1d, alpha, _ = self.parse_policy_v3(pol)
        sigma, caches = self.forward_wires(s_free)
        gs = torch.zeros((B, self.n), dtype=torch.float32, device=DEVICE)
        E_tot = torch.zeros(B, dtype=torch.float32, device=DEVICE)
        traj = None
        if self.blk_pack["m"] > 0:
            nw = self.blk_pack["m"] if mode == "sq_cl" else self.blk_pack["n_blk"]
            ones_blk = torch.ones((B, nw), dtype=torch.float32, device=DEVICE)
            traj = self._eval_pack_v3(
                self.blk_pack, mode, sigma, ones_blk, scale_1d, alpha, scale_global,
                gs, E_tot, None, want_traj=want_traj, keep_mat=keep_mat,
            )
        v_sq_oth = []
        if self.oth_pack["m"] > 0:
            self._eval_pack_v3(
                self.oth_pack, "sq_cl", sigma, a_oth, None, 1.0, 1.0,
                gs, E_tot, v_sq_oth, want_traj=False, keep_mat=False,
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

        V_oth = v_sq_oth[0] if v_sq_oth else torch.zeros((B, 0), device=DEVICE)
        return E_tot, V_oth, gs[:, self.free_t], traj


@torch.no_grad()
def run_epfl_integrator(
    dag: FastEPFLV3DAG,
    pol: str,
    integrator: str = "heun",
    dt: float = DT_MAX,
    step_cap: float = 0.35,
    eta: float = 0.20,
    scale_global: float = 1.0,
    B: int = BATCH,
    max_steps: int = STEPS,
    seed: int = 42,
    audit_renyi: bool = False,
):
    _, _, _, use_ert = dag.parse_policy_v3(pol)
    if integrator == "normgd":
        use_ert = False  # globally fixed weights for pure direction-field control
    m_oth = dag.oth_pack["m"]
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
    s = torch.empty((B, dag.d), dtype=torch.float32).uniform_(-0.85, 0.85, generator=gen).to(DEVICE)
    u_oth = torch.zeros((B, m_oth), dtype=torch.float32, device=DEVICE)
    ones_oth = torch.ones((B, m_oth), dtype=torch.float32, device=DEVICE)
    ever = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    ok_s0 = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    first_step_t = torch.full((B,), -1, dtype=torch.int32, device=DEVICE)
    x_saved = torch.zeros((B, dag.n), dtype=torch.int32, device=DEVICE)
    gn_s0_t = None
    cap_hits_t = torch.zeros((), dtype=torch.float32, device=DEVICE)
    snaps = {}

    for step in range(max_steps):
        if step % 6 == 0 or step == max_steps - 1:
            ok, x_cur = dag.check(s)
            if step == 0:
                ok_s0 = ok.clone()
            newly = ok & (~ever)
            ever |= ok
            first_step_t = torch.where(newly, torch.tensor(step, dtype=torch.int32, device=DEVICE), first_step_t)
            x_saved = torch.where(newly.unsqueeze(1), x_cur, x_saved)

        a1 = torch.exp(torch.clamp(u_oth, -25.0, 18.0)) if (use_ert and m_oth > 0) else ones_oth
        want_tr = audit_renyi and (step in AUDIT_STEPS) and (dag.blk_pack["n_blk"] > 0)
        _, V1, ds1, tr1 = dag.eval_policy_v3(pol, s, a1, scale_global=scale_global, want_traj=want_tr, keep_mat=False)
        if want_tr and tr1 is not None:
            snaps[step] = tr1

        if integrator == "heun":
            gn1 = torch.sqrt(torch.mean(ds1 * ds1, dim=1, keepdim=True) + 1e-12)
            if step == 0:
                gn_s0_t = gn1.mean()
            raw_dt1 = step_cap / gn1
            cap_hits_t = cap_hits_t + (raw_dt1 < dt).float().mean()
            dt1 = torch.clamp(raw_dt1, max=dt)
            sm = torch.clamp(s + dt1 * ds1, -1.0, 1.0)
            if use_ert and m_oth > 0:
                um = torch.clamp(u_oth + dt1 * V1, -25.0, 18.0)
                a2 = torch.exp(um)
            else:
                a2 = a1
            _, V2, ds2, _ = dag.eval_policy_v3(pol, sm, a2, scale_global=scale_global, want_traj=False)
            gn2 = torch.sqrt(torch.mean(ds2 * ds2, dim=1, keepdim=True) + 1e-12)
            dt2 = torch.minimum(dt1, step_cap / gn2)
            s = torch.clamp(s + 0.5 * dt2 * (ds1 + ds2), -1.0, 1.0)
            if use_ert and m_oth > 0:
                u_oth = torch.clamp(u_oth + 0.5 * dt2 * (V1 + V2), -25.0, 18.0)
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

    if audit_renyi and dag.blk_pack["n_blk"] > 0:
        a_f = torch.exp(torch.clamp(u_oth, -25.0, 18.0)) if (use_ert and m_oth > 0) else ones_oth
        _, _, _, tr_f = dag.eval_policy_v3(pol, s, a_f, scale_global=scale_global, want_traj=True, keep_mat=True)
        if tr_f is not None:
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
        assert sc.verify_cnf(dag.orig_clauses, x_saved[idx0].cpu().numpy()), "EPFL CPU VERIFY FAILED!"
    res = dict(
        hit_rate=hits / B, hits_total=hits, hits_s0=hits_s0, hits_grad=hits_grad,
        first_step=first_step, gpu_ms=round(gpu_ms, 1),
        gn_s0=round(float(gn_s0_t.item()), 6),
        cap_frac=round(float(cap_hits_t.item()) / max_steps, 4) if integrator == "heun" else 0.0,
    )
    if audit_renyi and snaps:
        res["audit"] = summarize_traj_audit(snaps, ever)
    return res


@torch.no_grad()
def selftest_epfl_v3(label: str, dag: FastEPFLV3DAG):
    s_t = torch.empty((4, dag.d), dtype=torch.float32, device=DEVICE).uniform_(-0.7, 0.7)
    a_t = torch.empty((4, dag.oth_pack["m"]), dtype=torch.float32, device=DEVICE).uniform_(0.5, 2.0) if dag.oth_pack["m"] > 0 else torch.ones((4, 0), device=DEVICE)
    for pol, sg in (("sq_cl", 1.0), ("m_sq_cl", 1.0), ("sq_agg", 1.0), ("lin_agg", 1.0), ("reg_090", 1.0), ("reg_090", 1.15)):
        _, _, ga, _ = dag.eval_policy_v3(pol, s_t, a_t, scale_global=sg)
        gn = torch.zeros_like(ga)
        for j in range(dag.d):
            sp, sm = s_t.clone(), s_t.clone(); sp[:, j] += 1e-3; sm[:, j] -= 1e-3
            Ep, _, _, _ = dag.eval_policy_v3(pol, sp, a_t, scale_global=sg)
            Em, _, _, _ = dag.eval_policy_v3(pol, sm, a_t, scale_global=sg)
            gn[:, j] = -(Ep - Em) / 2e-3
        rel = float((ga - gn).abs().max()) / max(1.0, float(ga.abs().max()))
        assert rel < 2e-3, f"V3 EPFL grad self-test FAILED on {label} {pol}: {rel}"
        emit("SELFTEST_V3_EPFL", label=label, policy=pol, sg=sg, grad_rel=round(rel, 7))


def build_epfl_instance(sp: dict, sd: int):
    path = os.path.join(EPFL_REPO, sp["rel_path"])
    blif_sha = sc.sha256_file(path)
    inputs, outputs, gates = sc.parse_blif_safe(path)
    sel_out = outputs if sp["out_indices"] is None else [outputs[i] for i in sp["out_indices"]]
    sel_in, sel_out, sub_gates = sc.extract_subcone(inputs, outputs, gates, sel_out)
    n_in = len(sel_in)
    rng = np.random.default_rng(sd)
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
    ok, lv, fv, cm, rem, _ = sc.compile_geo_elim_v2(nv, clauses, K_lin=K_LIN_V2, tau_J=-2.5)
    assert ok
    canon_blks = sc.extract_all_canonical_blocks(rem, max_k=7)
    dag = FastEPFLV3DAG(nv, clauses, lv, fv, cm, rem, canon_blks)
    return dag, blif_sha, len(canon_blks)


def main():
    t_all = time.perf_counter()
    torch.manual_seed(2026)

    orbits = sc.compute_b4_orbits_4_10()
    named = sc._build_named_k4_preds(orbits)
    emit("ENV_D", gpu=GPU_NAME, device=str(DEVICE), torch=torch.__version__, cuda=str(torch.version.cuda),
         batch=BATCH, steps=STEPS, out_json=OUT_JSON)

    results = dict(
        env=dict(gpu=GPU_NAME, device=str(DEVICE), torch=torch.__version__, cuda=str(torch.version.cuda), batch=BATCH, steps=STEPS),
        d1b_b4_50orbits_alpha090=[],
        d2a_synth_normgd=[],
        d2b_synth_heun_lr=[],
        d3a_synth_audit=[],
        d1a_epfl55_alpha090=[],
        d2a_epfl30_normgd=[],
        d2b_epfl30_heun_lr=[],
        d3b_epfl30_audit=[],
    )

    # Pre-build K4 bases for BOTH orbit seeds (100..102) and exact Exp 2 seeds (700..704)
    orbit_bases = {sd: sc.generate_k4_circuit_base(sd) for sd in ORBIT_SEEDS}
    orbit_dags = {sd: sc.FastK4BlockDAG(orbit_bases[sd]) for sd in ORBIT_SEEDS}
    exp2_bases = {sd: sc.generate_k4_circuit_base(sd) for sd in EXP2_SEEDS}
    exp2_dags = {sd: sc.FastK4BlockDAG(exp2_bases[sd]) for sd in EXP2_SEEDS}

    # Self-test K4 + warmup
    oc0, rc0, bc0, wA0, wB0 = sc.instantiate_k4_blocks(exp2_bases[700], named["Pred-Min"])
    exp2_dags[700].load_blocks(oc0, rc0, bc0, wA0, wB0)
    sc.selftest_k4(exp2_dags[700])
    _ = run_k4_integrator(exp2_dags[700], 1.0, 0.0, 0.0, integrator="heun", max_steps=6, seed=0)
    sc.sync_device()

    # =========================================================================
    # PART D1b: Out-of-Sample alpha=0.90 on ALL 50 B_4 Orbits (150 circuits)
    # =========================================================================
    t0 = time.perf_counter()
    for orb in orbits:
        pred = (orb["S_vecs"], orb["F_vecs"])
        for idx, sd in enumerate(ORBIT_SEEDS):
            dag = orbit_dags[sd]
            oc, rc, bc, wA, wB = sc.instantiate_k4_blocks(orbit_bases[sd], pred)
            dag.load_blocks(oc, rc, bc, wA, wB)
            m = float(dag.m_per_blk)  # 10.0

            gen_g = torch.Generator(device="cpu"); gen_g.manual_seed(42 + idx)
            s0_g = torch.empty((BATCH, dag.d), dtype=torch.float32).uniform_(-0.85, 0.85, generator=gen_g).to(DEVICE)
            _, g_ag, _, _ = dag.eval_mode(s0_g, 0.0, 1.0, 0.0)
            _, g_r9, _, _ = dag.eval_mode(s0_g, 0.10 * m, 0.90, 0.0)
            r9_ratio = float(torch.sqrt((g_ag * g_ag).mean()).item() / max(1e-12, torch.sqrt((g_r9 * g_r9).mean()).item()))

            for mname, cc, ca, cl in (
                ("sq_cl",         1.0,                 0.0,             0.0),
                ("sq_agg",        0.0,                 1.0,             0.0),
                ("lin_agg",       0.0,                 0.0,             1.0),
                ("reg_090",       0.10 * m,            0.90,            0.0),
                ("reg_090_gnorm", 0.10 * m * r9_ratio, 0.90 * r9_ratio, 0.0),
            ):
                r = run_k4_integrator(dag, cc, ca, cl, integrator="heun", seed=42 + idx)
                results["d1b_b4_50orbits_alpha090"].append(dict(
                    orbit_id=orb["orbit_id"], cls=orb["cls"], orbit_size=orb["orbit_size"],
                    alpha_star=orb["alpha_star"], instance=idx, seed=sd, mode=mname,
                    r9_gnorm_ratio=round(r9_ratio, 5), **r,
                ))
    emit("STAGE_DONE", stage="d1b_b4_50orbits_alpha090", sec=round(time.perf_counter() - t0, 2))
    save_ckpt(results, "d1b")

    # =========================================================================
    # PART D2a (Synth): Per-Step Normalized GD Sweep (exact Exp 2 seeds 700..704)
    # =========================================================================
    t0 = time.perf_counter()
    for variant in ("Pred-Min", "Mixed", "Pred-Saddle", "Pred-Grad"):
        pA = named["Pred-Min"] if variant == "Mixed" else named[variant]
        pB = named["Pred-Saddle"] if variant == "Mixed" else named[variant]
        for idx, sd in enumerate(EXP2_SEEDS):
            dag = exp2_dags[sd]
            oc, rc, bc, wA, wB = sc.instantiate_k4_blocks(exp2_bases[sd], pA, pB)
            dag.load_blocks(oc, rc, bc, wA, wB)
            m = float(dag.m_per_blk)
            for eta in NORMGD_ETAS:
                for mname, cc, ca, cl in (
                    ("sq_cl",   1.0,      0.0,  0.0),
                    ("sq_agg",  0.0,      1.0,  0.0),
                    ("lin_agg", 0.0,      0.0,  1.0),
                    ("reg_090", 0.10 * m, 0.90, 0.0),
                ):
                    r = run_k4_integrator(dag, cc, ca, cl, integrator="normgd", eta=eta, seed=42 + idx)
                    results["d2a_synth_normgd"].append(dict(
                        variant=variant, instance=idx, seed=sd, eta=eta, mode=mname, **r,
                    ))
    emit("STAGE_DONE", stage="d2a_synth_normgd", sec=round(time.perf_counter() - t0, 2))
    save_ckpt(results, "d2a_synth")

    # =========================================================================
    # PART D2b (Synth): Unnormalized Heun LR Sweep (exact Exp 2 seeds 700..704)
    # =========================================================================
    t0 = time.perf_counter()
    for variant in ("Pred-Min", "Mixed", "Pred-Saddle", "Pred-Grad"):
        pA = named["Pred-Min"] if variant == "Mixed" else named[variant]
        pB = named["Pred-Saddle"] if variant == "Mixed" else named[variant]
        for idx, sd in enumerate(EXP2_SEEDS):
            dag = exp2_dags[sd]
            oc, rc, bc, wA, wB = sc.instantiate_k4_blocks(exp2_bases[sd], pA, pB)
            dag.load_blocks(oc, rc, bc, wA, wB)
            m = float(dag.m_per_blk)
            for dt_v in HEUN_DTS:
                cap_v = 0.35 * (dt_v / DT_MAX)
                for mname, cc, ca, cl in (
                    ("sq_cl",   1.0,      0.0,  0.0),
                    ("m_sq_cl", m,        0.0,  0.0),
                    ("sq_agg",  0.0,      1.0,  0.0),
                    ("reg_090", 0.10 * m, 0.90, 0.0),
                ):
                    r = run_k4_integrator(dag, cc, ca, cl, integrator="heun", dt=dt_v, step_cap=cap_v, seed=42 + idx)
                    results["d2b_synth_heun_lr"].append(dict(
                        variant=variant, instance=idx, seed=sd, dt_max=dt_v, step_cap=round(cap_v, 4), mode=mname, **r,
                    ))
    emit("STAGE_DONE", stage="d2b_synth_heun_lr", sec=round(time.perf_counter() - t0, 2))
    save_ckpt(results, "d2b_synth")

    # =========================================================================
    # PART D3a (Synth): Stratified Rényi-2 Audit + Exact Exp 2 Bridge (seeds 700..704)
    # =========================================================================
    t0 = time.perf_counter()
    for variant in ("Pred-Min", "Mixed", "Pred-Saddle", "Pred-Grad"):
        pA = named["Pred-Min"] if variant == "Mixed" else named[variant]
        pB = named["Pred-Saddle"] if variant == "Mixed" else named[variant]
        for idx, sd in enumerate(EXP2_SEEDS):
            dag = exp2_dags[sd]
            oc, rc, bc, wA, wB = sc.instantiate_k4_blocks(exp2_bases[sd], pA, pB)
            dag.load_blocks(oc, rc, bc, wA, wB)
            m = float(dag.m_per_blk)
            gen_g = torch.Generator(device="cpu"); gen_g.manual_seed(42 + idx)
            s0_g = torch.empty((BATCH, dag.d), dtype=torch.float32).uniform_(-0.85, 0.85, generator=gen_g).to(DEVICE)
            _, g_cl, _, _ = dag.eval_mode(s0_g, 1.0, 0.0, 0.0)
            _, g_ag, _, _ = dag.eval_mode(s0_g, 0.0, 1.0, 0.0)
            gn_ratio = float(torch.sqrt((g_ag * g_ag).mean()).item() / max(1e-12, torch.sqrt((g_cl * g_cl).mean()).item()))

            for mname, cc, ca, cl in (
                ("sq_cl",       1.0,      0.0,  0.0),
                ("m_sq_cl",     m,        0.0,  0.0),
                ("sq_cl_gnorm", gn_ratio, 0.0,  0.0),
                ("sq_agg",      0.0,      1.0,  0.0),
                ("lin_agg",     0.0,      0.0,  1.0),
                ("reg_090",     0.10 * m, 0.90, 0.0),
            ):
                r = run_k4_integrator(dag, cc, ca, cl, integrator="heun", seed=42 + idx, audit_renyi=True)
                results["d3a_synth_audit"].append(dict(
                    variant=variant, instance=idx, seed=sd, integrator="heun", mode=mname, **r,
                ))
            for mname, cc, ca, cl in (
                ("sq_cl",   1.0,      0.0,  0.0),
                ("sq_agg",  0.0,      1.0,  0.0),
                ("lin_agg", 0.0,      0.0,  1.0),
                ("reg_090", 0.10 * m, 0.90, 0.0),
            ):
                r = run_k4_integrator(dag, cc, ca, cl, integrator="normgd", eta=0.20, seed=42 + idx, audit_renyi=True)
                results["d3a_synth_audit"].append(dict(
                    variant=variant, instance=idx, seed=sd, integrator="normgd_0.20", mode=mname, **r,
                ))
    emit("STAGE_DONE", stage="d3a_synth_audit", sec=round(time.perf_counter() - t0, 2))
    save_ckpt(results, "d3a_synth")

    # =========================================================================
    # EPFL SETUP + SELF-TEST + PARTS D1a, D2a, D2b, D3b (one compile per instance!)
    # =========================================================================
    if not os.path.exists(EPFL_REPO):
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/lsils/benchmarks.git", EPFL_REPO])

    did_epfl_st = False
    t_epfl_all = time.perf_counter()
    for sp in EPFL_ALL11:
        t_cfg = time.perf_counter()
        is_rep6 = sp["name"] in EPFL_REP6_NAMES
        for idx, sd in enumerate(EPFL_SEEDS):
            dag_e, blif_sha, n_blks = build_epfl_instance(sp, sd)
            if not did_epfl_st and sp["name"] == "epfl_square_sz_o0_12":
                selftest_epfl_v3("epfl_square_sz_o0_12", dag_e)
                did_epfl_st = True

            # --- Part D1a: Out-of-Sample alpha=0.90 on ALL 55 EPFL instances (Exp 3 protocol) ---
            if n_blks == 0:
                # 2-input AIG: all policies algebraically identical to sq_cl
                r_aig = run_epfl_integrator(dag_e, "sq_cl", integrator="heun", seed=42 + idx)
                for pol in ("sq_cl", "sq_agg", "lin_agg", "reg_090", "reg_090_gnorm"):
                    results["d1a_epfl55_alpha090"].append(dict(
                        circuit=sp["name"], pred=sp["pred"], blif_sha=blif_sha,
                        instance=idx, seed=sd, d_free=dag_e.d, n_blks=0, m_oth=dag_e.oth_pack["m"],
                        policy=pol, dedup=(pol != "sq_cl"), sg=1.0, **r_aig,
                    ))
            else:
                # Compute initial RMS grad ratio for reg_090_gnorm matched to sq_agg
                gen_g = torch.Generator(device="cpu"); gen_g.manual_seed(42 + idx)
                s0_g = torch.empty((BATCH, dag_e.d), dtype=torch.float32).uniform_(-0.85, 0.85, generator=gen_g).to(DEVICE)
                ones_o = torch.ones((BATCH, dag_e.oth_pack["m"]), dtype=torch.float32, device=DEVICE)
                _, _, g_ag, _ = dag_e.eval_policy_v3("sq_agg", s0_g, ones_o)
                _, _, g_r9, _ = dag_e.eval_policy_v3("reg_090", s0_g, ones_o)
                r9_sg = float(torch.sqrt((g_ag * g_ag).mean()).item() / max(1e-12, torch.sqrt((g_r9 * g_r9).mean()).item()))

                for pol, sg in (
                    ("sq_cl",         1.0),
                    ("sq_agg",        1.0),
                    ("lin_agg",       1.0),
                    ("reg_090",       1.0),
                    ("reg_090_gnorm", r9_sg),
                ):
                    r = run_epfl_integrator(dag_e, pol, integrator="heun", scale_global=sg, seed=42 + idx)
                    results["d1a_epfl55_alpha090"].append(dict(
                        circuit=sp["name"], pred=sp["pred"], blif_sha=blif_sha,
                        instance=idx, seed=sd, d_free=dag_e.d, n_blks=n_blks, m_oth=dag_e.oth_pack["m"],
                        policy=pol, dedup=False, sg=round(sg, 5), **r,
                    ))

            # --- Parts D2a, D2b, D3b on the 6 representative LUT-6 circuits (30 instances) ---
            if is_rep6:
                # D2a: Per-step Normalized GD LR sweep (globally fixed weights)
                for eta in NORMGD_ETAS:
                    want_aud = (abs(eta - 0.20) < 1e-9)
                    for pol in ("sq_cl_noert", "sq_agg_noert", "lin_agg_noert", "reg_090_noert"):
                        r = run_epfl_integrator(dag_e, pol, integrator="normgd", eta=eta, seed=42 + idx, audit_renyi=want_aud)
                        row_d2a = dict(
                            circuit=sp["name"], instance=idx, seed=sd, d_free=dag_e.d,
                            n_blks=n_blks, m_oth=dag_e.oth_pack["m"], eta=eta, policy=pol,
                            hit_rate=r["hit_rate"], hits_total=r["hits_total"], hits_s0=r["hits_s0"],
                            hits_grad=r["hits_grad"], first_step=r["first_step"], gpu_ms=r["gpu_ms"], gn_s0=r["gn_s0"],
                        )
                        results["d2a_epfl30_normgd"].append(row_d2a)
                        if want_aud:
                            results["d3b_epfl30_audit"].append(dict(
                                circuit=sp["name"], instance=idx, seed=sd, d_free=dag_e.d,
                                n_blks=n_blks, m_oth=dag_e.oth_pack["m"], integrator="normgd_0.20", policy=pol, **r,
                            ))

                # D2b: Unnormalized Heun LR sweep (globally fixed weights noERT)
                for dt_v in HEUN_DTS:
                    cap_v = 0.35 * (dt_v / DT_MAX)
                    want_aud = (abs(dt_v - DT_MAX) < 1e-9)
                    pols_heun = ("sq_cl_noert", "m_sq_cl_noert", "sq_agg_noert", "lin_agg_noert", "reg_090_noert") if want_aud else ("sq_cl_noert", "m_sq_cl_noert", "sq_agg_noert", "reg_090_noert")
                    for pol in pols_heun:
                        r = run_epfl_integrator(dag_e, pol, integrator="heun", dt=dt_v, step_cap=cap_v, seed=42 + idx, audit_renyi=want_aud)
                        if pol != "lin_agg_noert":
                            results["d2b_epfl30_heun_lr"].append(dict(
                                circuit=sp["name"], instance=idx, seed=sd, d_free=dag_e.d,
                                n_blks=n_blks, m_oth=dag_e.oth_pack["m"], dt_max=dt_v, step_cap=round(cap_v, 4),
                                policy=pol, hit_rate=r["hit_rate"], hits_total=r["hits_total"],
                                hits_s0=r["hits_s0"], hits_grad=r["hits_grad"], first_step=r["first_step"],
                                gpu_ms=r["gpu_ms"], gn_s0=r["gn_s0"], cap_frac=r["cap_frac"],
                            ))
                        if want_aud:
                            results["d3b_epfl30_audit"].append(dict(
                                circuit=sp["name"], instance=idx, seed=sd, d_free=dag_e.d,
                                n_blks=n_blks, m_oth=dag_e.oth_pack["m"], integrator="heun_0.12_noert", policy=pol, **r,
                            ))

            del dag_e
        emit("EPFL_CFG_DONE", circuit=sp["name"], is_rep6=is_rep6, sec=round(time.perf_counter() - t_cfg, 2))
        save_ckpt(results, f"epfl_{sp['name']}")

    emit("SESSION_D_COMPLETE", total_sec=round(time.perf_counter() - t_all, 1), out_json=OUT_JSON)


if __name__ == "__main__":
    main()
