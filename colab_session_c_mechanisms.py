#!/usr/bin/env python3
"""
COLAB T4 SESSION C — Mechanism Isolation, Spectral Interpolation, and Exhaustive B_4 Census.

Three fast, unified GPU experiments addressing scale vs. geometry, Rényi-2 dispersion,
spectral transition, globally fixed weights, and predicate generalization:

  Part 1A — Synthetic Scale Ablation (M1, globally fixed weights):
    20 instances (Pred-Min, Pred-Saddle, Pred-Grad, Mixed x 5 seeds) across 8 scale controls:
      sq_cl, m_sq_cl, sq_cl_gnorm, sq_agg, sq_agg_div_m, lin_agg, lin_agg_div_2k, lin_agg_m_div_2k.

  Part 1B — Real EPFL Heterogeneous Scale Ablation (M1) + Global ERT-off (M7):
    30 instances across 6 representative LUT-6 EPFL configs (square_sz, mult_dp, adder_dp,
    int2float_dp, cavlc_sz, i2c_sz x 5 seeds) across 10 policies:
      [ERT on ungrouped]: sq_cl, m_sq_cl, sq_agg, sq_agg_div_m, lin_agg, lin_agg_div_2k
      [ERT globally OFF]: sq_cl_noert, m_sq_cl_noert, sq_agg_noert, sq_agg_div_m_noert
    Tracks Rényi-2 entropy H2(p)/ln(m) and collision concentration sum(p_v^2) along trajectories.

  Part 2 — Continuous Spectral Interpolation E_alpha = (1-a) E_sq_cl + (a/m) E_sq_agg:
    9 alpha values in {0.0, 0.15, 0.25, 0.50, 0.65, 0.75, 0.85, 0.95, 1.0} across 4 circuits (5 seeds each):
      StrictMin-Weak (B_4 orbit #49, a* = 0.191), Pred-Min (orbit #48, a* = 0.750),
      XOR4 (a* = 1.000), and Pred-Saddle (orbit #47, no threshold).

  Part 3 — 100% Exhaustive B_4-Orbit Sweep of ALL C(16, 10) = 8,008 (k=4, |F|=10) Predicates:
    All 50 distinct B_4 equivalence classes x 3 instances x 4 energies (sq_cl, sq_agg, sq_agg_div_m, lin_agg).

Protocol invariants:
  - B = 4,096, STEPS = 120, dt_max = 0.12, step cap 0.35 / ||grad||_rms, float32
  - Exact finite-difference gradient self-tests (< 2e-3) on ALL energy modes before any run
  - Independent CPU verify_cnf on original uncompiled CNF for every first hit
"""
from __future__ import annotations
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

print("BOOT_SESSION_C", flush=True)
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    GPU_NAME = torch.cuda.get_device_name(0)
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    GPU_NAME = "Apple Silicon MPS"
else:
    DEVICE = torch.device("cpu")
    GPU_NAME = "CPU"
print(f"Device: {DEVICE} ({GPU_NAME}) | PyTorch: {torch.__version__}", flush=True)


def sync_device():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


BATCH = 4096
STEPS = 120
DT_MAX = 0.12
K_LIN_V2 = 8
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/tmp"
_LOCAL_EPFL = os.path.join(os.path.dirname(_SCRIPT_DIR), "epfl_benchmarks")
EPFL_REPO = _LOCAL_EPFL if os.path.isdir(_LOCAL_EPFL) else "/tmp/epfl_benchmarks"
OUT_JSON = os.environ.get("EXP4_OUT_JSON", os.path.join(_SCRIPT_DIR, "results", "risultati_exp4_mechanisms.json") if os.path.isdir(_LOCAL_EPFL) else "/tmp/risultati_exp4_mechanisms.json")

VERTS4 = np.array([[1 - 2 * ((i >> j) & 1) for j in range(4)] for i in range(16)], dtype=np.int8)
VERTS4_F = VERTS4.astype(np.float64)


def emit(event, **values):
    print(event, json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_cnf(clauses: List[List[int]], bits: np.ndarray) -> bool:
    for cl in clauses:
        if not any((bits[abs(l) - 1] == 1) if l > 0 else (bits[abs(l) - 1] == 0) for l in cl):
            return False
    return True


# ---------------------------------------------------------------------------
# 1. Exact B_4 Orbit Census of All C(16, 10) = 8,008 Predicates (< 0.03s CPU)
# ---------------------------------------------------------------------------
def compute_b4_orbits_4_10():
    perms = []
    for p in itertools.permutations(range(4)):
        for signs in itertools.product((0, 1), repeat=4):
            mapping = [0] * 16
            for i in range(16):
                nv = 0
                for j in range(4):
                    nv |= ((((i >> p[j]) & 1) ^ signs[j]) << j)
                mapping[i] = nv
            perms.append(mapping)
    b4_bits = [[1 << g[v] for v in range(16)] for g in perms]
    all_16 = set(range(16))
    seen = {}
    reps = []

    for S in itertools.combinations(range(16), 6):
        s_mask = 0
        for v in S:
            s_mask |= (1 << v)
        if s_mask in seen:
            continue
        orb = set()
        canon = 1 << 17
        for gb in b4_bits:
            nm = gb[S[0]] | gb[S[1]] | gb[S[2]] | gb[S[3]] | gb[S[4]] | gb[S[5]]
            orb.add(nm)
            if nm < canon:
                canon = nm
        F_idxs = tuple(sorted(all_16 - set(S)))
        F = VERTS4_F[list(F_idxs)]
        s_vec = F.sum(axis=0)
        G = F.T @ F
        eigs = np.linalg.eigvalsh(G)
        lmin = float(eigs[0])
        snorm = float(np.linalg.norm(s_vec))
        margin = lmin - 5.0
        if snorm < 1e-12:
            cls = "strict_min" if margin > 1e-9 else ("boundary_stat" if abs(margin) <= 1e-9 else "saddle")
        else:
            cls = "non_stat_pos" if margin > 1e-9 else ("non_stat_bound" if abs(margin) <= 1e-9 else "non_stat_indef")
        info = dict(
            canon_S_mask=canon,
            S_vecs=[tuple(int(x) for x in VERTS4[i]) for i in S],
            F_vecs=[tuple(int(x) for x in VERTS4[i]) for i in F_idxs],
            orbit_size=len(orb),
            cls=cls,
            s_norm=round(snorm, 6),
            lmin=round(lmin, 6),
            margin=round(margin, 6),
            alpha_star=(round(2.0 - 10.0 / lmin, 6) if cls == "strict_min" else None),
        )
        for nm in orb:
            seen[nm] = canon
        reps.append(info)

    reps.sort(key=lambda r: (r["cls"], -r["margin"], r["s_norm"], r["canon_S_mask"]))
    assert len(reps) == 50 and sum(r["orbit_size"] for r in reps) == 8008
    for idx, r in enumerate(reps):
        r["orbit_id"] = idx
    return reps


# Named Experiment 2 predicates (exact match to colab_session_a_exp1_exp2.py)
def _build_named_k4_preds(orbits):
    all4 = list(itertools.product((1, -1), repeat=4))
    pm_S = [v for v in all4 if sum(1 for x in v if x == -1) == 2]
    ps_S = [(1,1,1,1),(-1,-1,-1,-1),(1,1,-1,-1),(-1,-1,1,1),(1,1,-1,1),(-1,-1,1,-1)]
    pg_S = [(1,1,1,1),(-1,1,1,1),(1,-1,1,1),(1,1,-1,1),(1,1,1,-1),(1,1,-1,-1)]
    xor4_S = [v for v in all4 if sum(1 for x in v if x == -1) % 2 == 0]
    weak_orb = next(r for r in orbits if r["cls"] == "strict_min" and r["orbit_size"] == 96)
    return {
        "Pred-Min":       (pm_S, [v for v in all4 if v not in set(pm_S)]),
        "Pred-Saddle":    (ps_S, [v for v in all4 if v not in set(ps_S)]),
        "Pred-Grad":      (pg_S, [v for v in all4 if v not in set(pg_S)]),
        "StrictMin-Weak": (weak_orb["S_vecs"], weak_orb["F_vecs"]),
        "XOR4":           (xor4_S, [v for v in all4 if v not in set(xor4_S)]),
    }


# ---------------------------------------------------------------------------
# 2. Synthetic 2-Layer Circuit Generator (verbatim topology from Exp 2)
# ---------------------------------------------------------------------------
class MixedNode:
    def __init__(self, kind, out, inputs, input_signs, const_sign=1.0):
        self.kind, self.out, self.inputs, self.input_signs, self.const_sign = kind, out, inputs, input_signs, const_sign


def _add_and_signed(cl, o, a, sa, b, sb):
    la = a if sa > 0 else -a; lb = b if sb > 0 else -b
    cl.extend([[-o, la], [-o, lb], [o, -la, -lb]])


def _add_maj_signed(cl, o, a, sa, b, sb, c, sc):
    la = a if sa > 0 else -a; lb = b if sb > 0 else -b; lc = c if sc > 0 else -c
    cl.extend([[-o, la, lb], [-o, la, lc], [-o, lb, lc], [o, -la, -lb], [o, -la, -lc], [o, -lb, -lc]])


def _add_xor2(cl, o, a, b, rhs=0):
    for bo in (0, 1):
        for ba in (0, 1):
            for bb in (0, 1):
                if (bo ^ ba ^ bb) != rhs:
                    cl.append([o if bo == 0 else -o, a if ba == 0 else -a, b if bb == 0 else -b])


def _balanced_draw(rng, pool, counts_needed):
    pool = list(pool); bag = []; out = []
    for k in counts_needed:
        picked = []; used = set()
        while len(picked) < k:
            if not bag:
                bag = list(pool); rng.shuffle(bag)
            cand = bag.pop()
            if cand not in used:
                used.add(cand); picked.append(int(cand))
            else:
                rem = [v for v in pool if v not in used]
                c2 = int(rem[int(rng.integers(0, len(rem)))])
                used.add(c2); picked.append(c2)
        out.append(picked)
    return out


def generate_k4_circuit_base(seed: int, d: int = 22, n_l1: int = 30, n_l2: int = 48, n_blocks: int = 24):
    """Generates the shared 2-layer DAG and wire tuples ONCE per seed (reusable across predicates!)."""
    rng = np.random.default_rng(seed)
    lo_hw, hi_hw = int(round(0.40 * d)), int(round(0.60 * d))
    while True:
        x_star = rng.integers(0, 2, size=d, dtype=np.int8)
        if lo_hw <= int(np.sum(x_star)) <= hi_hw:
            break
    n_tot = d + n_l1 + n_l2
    x_all = np.zeros(n_tot, dtype=np.int8); x_all[:d] = x_star
    dag_clauses, lv1_nodes, lv2_nodes = [], [], []

    kinds_l1 = (["AND", "MAJ", "XOR"] * ((n_l1 + 2) // 3))[:n_l1]
    in_l1 = _balanced_draw(rng, range(d), [3 if k == "MAJ" else 2 for k in kinds_l1])
    for idx, (knd, ins) in enumerate(zip(kinds_l1, in_l1)):
        out_v = d + idx
        if knd == "AND":
            sgn = [1.0 if rng.integers(0, 2) == 0 else -1.0 for _ in range(2)]
            lv1_nodes.append(MixedNode("AND", out_v, ins, sgn, 1.0))
            _add_and_signed(dag_clauses, out_v + 1, ins[0] + 1, sgn[0], ins[1] + 1, sgn[1])
            b0 = x_all[ins[0]] if sgn[0] > 0 else (1 - x_all[ins[0]])
            b1 = x_all[ins[1]] if sgn[1] > 0 else (1 - x_all[ins[1]])
            x_all[out_v] = b0 & b1
        elif knd == "MAJ":
            sgn = [1.0 if rng.integers(0, 2) == 0 else -1.0 for _ in range(3)]
            lv1_nodes.append(MixedNode("MAJ", out_v, ins, sgn, 1.0))
            _add_maj_signed(dag_clauses, out_v + 1, ins[0] + 1, sgn[0], ins[1] + 1, sgn[1], ins[2] + 1, sgn[2])
            b0 = x_all[ins[0]] if sgn[0] > 0 else (1 - x_all[ins[0]])
            b1 = x_all[ins[1]] if sgn[1] > 0 else (1 - x_all[ins[1]])
            b2 = x_all[ins[2]] if sgn[2] > 0 else (1 - x_all[ins[2]])
            x_all[out_v] = 1 if (int(b0) + int(b1) + int(b2)) >= 2 else 0
        else:
            rhs = int(rng.integers(0, 2))
            lv1_nodes.append(MixedNode("XOR", out_v, ins, [1.0, 1.0], 1.0 if rhs == 0 else -1.0))
            _add_xor2(dag_clauses, out_v + 1, ins[0] + 1, ins[1] + 1, rhs)
            x_all[out_v] = x_all[ins[0]] ^ x_all[ins[1]] ^ rhs

    l1_pool = list(range(d, d + n_l1))
    kinds_l2 = (["AND", "MAJ", "XOR"] * ((n_l2 + 2) // 3))[:n_l2]
    in_l2 = _balanced_draw(rng, l1_pool, [3 if k == "MAJ" else 2 for k in kinds_l2])
    for idx, (knd, ins) in enumerate(zip(kinds_l2, in_l2)):
        out_v = d + n_l1 + idx
        if knd == "AND":
            sgn = [1.0 if rng.integers(0, 2) == 0 else -1.0 for _ in range(2)]
            lv2_nodes.append(MixedNode("AND", out_v, ins, sgn, 1.0))
            _add_and_signed(dag_clauses, out_v + 1, ins[0] + 1, sgn[0], ins[1] + 1, sgn[1])
            b0 = x_all[ins[0]] if sgn[0] > 0 else (1 - x_all[ins[0]])
            b1 = x_all[ins[1]] if sgn[1] > 0 else (1 - x_all[ins[1]])
            x_all[out_v] = b0 & b1
        elif knd == "MAJ":
            sgn = [1.0 if rng.integers(0, 2) == 0 else -1.0 for _ in range(3)]
            lv2_nodes.append(MixedNode("MAJ", out_v, ins, sgn, 1.0))
            _add_maj_signed(dag_clauses, out_v + 1, ins[0] + 1, sgn[0], ins[1] + 1, sgn[1], ins[2] + 1, sgn[2])
            b0 = x_all[ins[0]] if sgn[0] > 0 else (1 - x_all[ins[0]])
            b1 = x_all[ins[1]] if sgn[1] > 0 else (1 - x_all[ins[1]])
            b2 = x_all[ins[2]] if sgn[2] > 0 else (1 - x_all[ins[2]])
            x_all[out_v] = 1 if (int(b0) + int(b1) + int(b2)) >= 2 else 0
        else:
            rhs = int(rng.integers(0, 2))
            lv2_nodes.append(MixedNode("XOR", out_v, ins, [1.0, 1.0], 1.0 if rhs == 0 else -1.0))
            _add_xor2(dag_clauses, out_v + 1, ins[0] + 1, ins[1] + 1, rhs)
            x_all[out_v] = x_all[ins[0]] ^ x_all[ins[1]] ^ rhs

    half_l2 = n_l2 // 2
    grp_A = list(range(d + n_l1, d + n_l1 + half_l2))
    grp_B = list(range(d + n_l1 + half_l2, d + n_l1 + n_l2))
    half_b = n_blocks // 2

    def _sample_balanced_tuples(pool, nb):
        tups, seen = [], set()
        for t in _balanced_draw(rng, pool, [4] * (nb * 2)):
            vt = tuple(sorted(t))
            if vt not in seen: seen.add(vt); tups.append(vt)
            if len(tups) == nb: break
        while len(tups) < nb:
            vt = tuple(sorted(int(v) for v in rng.choice(pool, size=4, replace=False)))
            if vt not in seen: seen.add(vt); tups.append(vt)
        return tups

    tups_A = _sample_balanced_tuples(grp_A, half_b)
    tups_B = _sample_balanced_tuples(grp_B, half_b)
    all_tups = [(vt, "A") for vt in tups_A] + [(vt, "B") for vt in tups_B]
    target_idxs_6 = [int(rng.integers(0, 6)) for _ in range(n_blocks)]
    target_idxs_8 = [int(rng.integers(0, 8)) for _ in range(n_blocks)]
    return dict(
        n_tot=n_tot, d=d, x_all=x_all, dag_clauses=dag_clauses,
        lvls=[lv1_nodes, lv2_nodes], fvars=list(range(d)),
        all_tups=all_tups, target_idxs_6=target_idxs_6, target_idxs_8=target_idxs_8,
    )


def instantiate_k4_blocks(base, pred_A, pred_B=None):
    """Instantiates canonical 4-wire blocks on a shared base circuit (instant on CPU)."""
    if pred_B is None:
        pred_B = pred_A
    sigma_star = 1 - 2 * base["x_all"].astype(np.int8)
    tidxs = base["target_idxs_6"] if len(pred_A[0]) == 6 else base["target_idxs_8"]
    rem_clauses = []
    blocks_cidxs = []
    grpA_wires, grpB_wires = set(), set()
    for (vt, grp), tidx in zip(base["all_tups"], tidxs):
        S_list, F_list = pred_A if grp == "A" else pred_B
        s_target = S_list[tidx % len(S_list)]
        pol = tuple(int(s_target[j]) * int(sigma_star[vt[j]]) for j in range(4))
        cidxs = []
        for fv in F_list:
            fvp = tuple(int(pol[j]) * int(fv[j]) for j in range(4))
            cidxs.append(len(rem_clauses))
            rem_clauses.append([int((vt[j] + 1) * fvp[j]) for j in range(4)])
        blocks_cidxs.append((vt, cidxs))
        if grp == "A": grpA_wires.update(vt)
        else: grpB_wires.update(vt)
    orig_clauses = base["dag_clauses"] + rem_clauses
    assert verify_cnf(orig_clauses, base["x_all"]), "Planted solution failed orig_clauses!"
    return orig_clauses, rem_clauses, blocks_cidxs, sorted(grpA_wires), sorted(grpB_wires)


# ---------------------------------------------------------------------------
# 3. Ultra-Fast Unrolled k=4 GPU Engine (Parts 1A, 2, 3)
# ---------------------------------------------------------------------------
class FastK4BlockDAG:
    """
    Unrolled k=4 GPU engine with zero Python loops inside the clause kernel.
    Supports exact scale controls, continuous interpolation E_alpha, and Rényi-2 tracking.
    """
    def __init__(self, base):
        self.n = base["n_tot"]
        self.d = base["d"]
        self.lvls = base["lvls"]
        self.free_t = torch.tensor(base["fvars"], dtype=torch.long, device=DEVICE)
        self.const_sigma = torch.ones(self.n, dtype=torch.float32, device=DEVICE)
        self.const_bits = torch.zeros(self.n, dtype=torch.int32, device=DEVICE)

        # Pack the 2-layer DAG ONCE per seed!
        self.gpu_levels = []
        for lv in self.lvls:
            pk = {}
            ands = [g for g in lv if g.kind == "AND"]
            majs = [g for g in lv if g.kind == "MAJ"]
            x2s  = [g for g in lv if g.kind == "XOR" and len(g.inputs) == 2]
            if ands:
                pk["AND"] = tuple(torch.tensor(arr, dtype=dt, device=DEVICE) for arr, dt in [
                    ([g.out for g in ands], torch.long), ([g.inputs[0] for g in ands], torch.long),
                    ([g.inputs[1] for g in ands], torch.long), ([g.input_signs[0] for g in ands], torch.float32),
                    ([g.input_signs[1] for g in ands], torch.float32),
                ])
            if majs:
                pk["MAJ"] = tuple(torch.tensor(arr, dtype=dt, device=DEVICE) for arr, dt in [
                    ([g.out for g in majs], torch.long), ([g.inputs[0] for g in majs], torch.long),
                    ([g.inputs[1] for g in majs], torch.long), ([g.inputs[2] for g in majs], torch.long),
                    ([g.input_signs[0] for g in majs], torch.float32), ([g.input_signs[1] for g in majs], torch.float32),
                    ([g.input_signs[2] for g in majs], torch.float32),
                ])
            if x2s:
                xcs = np.array([g.const_sign for g in x2s], dtype=np.float32)
                pk["XOR2"] = (
                    torch.tensor([g.out for g in x2s], dtype=torch.long, device=DEVICE),
                    torch.tensor([g.inputs[0] for g in x2s], dtype=torch.long, device=DEVICE),
                    torch.tensor([g.inputs[1] for g in x2s], dtype=torch.long, device=DEVICE),
                    torch.tensor(xcs, dtype=torch.float32, device=DEVICE),
                    torch.tensor((xcs < 0).astype(np.int32), dtype=torch.int32, device=DEVICE),
                )
            self.gpu_levels.append(pk)

    def load_blocks(self, orig_clauses, rem_clauses, blocks_cidxs, wA, wB):
        self.orig_clauses = orig_clauses
        self.n_blk = len(blocks_cidxs)
        self.m_per_blk = len(blocks_cidxs[0][1])
        M = len(rem_clauses)
        assert M == self.n_blk * self.m_per_blk

        # Compact block-level K16 representation: (nb, 4) wire indices + (nb, 4, 4) forbidden mask!
        # Eliminates 10x redundant clause-level gathers (24 blocks vs 240 clauses)!
        blk_vars = np.zeros((self.n_blk, 4), dtype=np.int64)
        M16 = np.zeros((self.n_blk, 4, 4), dtype=np.float32)
        for bi, (vt, cidxs) in enumerate(blocks_cidxs):
            blk_vars[bi] = vt
            pos_of = {v: j for j, v in enumerate(vt)}
            for ci in cidxs:
                cl = rem_clauses[ci]
                bits = [0, 0, 0, 0]
                for l in cl:
                    bits[pos_of[abs(l) - 1]] = 0 if l > 0 else 1
                i01 = (bits[0] << 1) | bits[1]
                i23 = (bits[2] << 1) | bits[3]
                M16[bi, i01, i23] = 1.0

        self.blk_vars = torch.tensor(blk_vars, dtype=torch.long, device=DEVICE)       # (nb, 4)
        self.blk_vars_flat = self.blk_vars.reshape(-1)                                # (4*nb,)
        self.M16 = torch.tensor(M16, dtype=torch.float32, device=DEVICE).unsqueeze(0) # (1, nb, 4, 4)
        self.M16_flat = torch.tensor(M16.reshape(self.n_blk, 16) > 0.5, dtype=torch.bool, device=DEVICE)  # (nb, 16)
        self.blk_arange = torch.arange(self.n_blk, dtype=torch.long, device=DEVICE).unsqueeze(0)
        self.wA_t = torch.tensor(wA, dtype=torch.long, device=DEVICE)
        self.wB_t = torch.tensor(wB, dtype=torch.long, device=DEVICE)

    @torch.no_grad()
    def forward_wires(self, s_free):
        B = s_free.shape[0]
        sigma = self.const_sigma.unsqueeze(0).expand(B, self.n).clone()
        sigma[:, self.free_t] = s_free
        caches = []
        for pk in self.gpu_levels:
            clv = {}
            if "AND" in pk:
                o, i0, i1, s0, s1 = pk["AND"]
                ta, tb = -s0 * sigma[:, i0], -s1 * sigma[:, i1]
                sigma[:, o] = 0.5 * (1.0 - ta - tb - ta * tb); clv["AND"] = (ta, tb)
            if "MAJ" in pk:
                o, i0, i1, i2, s0, s1, s2 = pk["MAJ"]
                ta, tb, tc = -s0 * sigma[:, i0], -s1 * sigma[:, i1], -s2 * sigma[:, i2]
                sigma[:, o] = -0.5 * (ta + tb + tc - ta * tb * tc); clv["MAJ"] = (ta, tb, tc)
            if "XOR2" in pk:
                xo, i0, i1, xcs, _ = pk["XOR2"]; s0v, s1v = sigma[:, i0], sigma[:, i1]
                sigma[:, xo] = xcs.unsqueeze(0) * s0v * s1v; clv["XOR2"] = (s0v, s1v)
            caches.append(clv)
        return sigma, caches

    @torch.no_grad()
    def check_bits(self, x_free_bits):
        B = x_free_bits.shape[0]
        x = self.const_bits.unsqueeze(0).expand(B, self.n).clone()
        x[:, self.free_t] = x_free_bits
        for pk in self.gpu_levels:
            if "AND" in pk:
                o, i0, i1, s0, s1 = pk["AND"]
                x[:, o] = torch.where(s0 > 0, x[:, i0], 1 - x[:, i0]) & torch.where(s1 > 0, x[:, i1], 1 - x[:, i1])
            if "MAJ" in pk:
                o, i0, i1, i2, s0, s1, s2 = pk["MAJ"]
                x[:, o] = ((torch.where(s0 > 0, x[:, i0], 1 - x[:, i0]) + torch.where(s1 > 0, x[:, i1], 1 - x[:, i1]) + torch.where(s2 > 0, x[:, i2], 1 - x[:, i2])) >= 2).to(torch.int32)
            if "XOR2" in pk:
                xo, i0, i1, _, xcb = pk["XOR2"]; x[:, xo] = x[:, i0] ^ x[:, i1] ^ xcb.unsqueeze(0)
        xb = x[:, self.blk_vars]  # (B, nb, 4)
        idx16 = (xb[:, :, 0] << 3) | (xb[:, :, 1] << 2) | (xb[:, :, 2] << 1) | xb[:, :, 3]
        ok_rem = (~self.M16_flat[self.blk_arange, idx16]).all(dim=1)
        return ok_rem, x

    @torch.no_grad()
    def check(self, s_free):
        return self.check_bits((s_free < 0.0).to(torch.int32))

    @torch.no_grad()
    def eval_mode(self, s_free, c_cl: float, c_agg: float, c_lin: float, compute_renyi: bool = False):
        """
        Ultra-fast K16 block-tensor contraction for k=4 canonical blocks:
          E = c_cl * sum_{b,v} K_v^2 + c_agg * sum_b S_b^2 + c_lin * sum_b S_b
        Gathers only (B, nb, 4) wires (10x less bandwidth than clause-level)!
        """
        B = s_free.shape[0]
        sigma, caches = self.forward_wires(s_free)
        nb, m = self.n_blk, self.m_per_blk
        hb = sigma[:, self.blk_vars]  # (B, nb, 4)
        p_pos = 0.5 * (1.0 + hb)      # (B, nb, 4)
        p_neg = 0.5 * (1.0 - hb)      # (B, nb, 4)
        p0_p, p1_p, p2_p, p3_p = p_pos[:, :, 0], p_pos[:, :, 1], p_pos[:, :, 2], p_pos[:, :, 3]
        p0_n, p1_n, p2_n, p3_n = p_neg[:, :, 0], p_neg[:, :, 1], p_neg[:, :, 2], p_neg[:, :, 3]

        q01 = torch.stack([p0_p * p1_p, p0_p * p1_n, p0_n * p1_p, p0_n * p1_n], dim=2)  # (B, nb, 4)
        q23 = torch.stack([p2_p * p3_p, p2_p * p3_n, p2_n * p3_p, p2_n * p3_n], dim=2)  # (B, nb, 4)
        KF = (q01.unsqueeze(3) * q23.unsqueeze(2)) * self.M16  # (B, nb, 4, 4)
        S_b = KF.sum(dim=(2, 3))  # (B, nb)

        E_tot = torch.zeros(B, dtype=torch.float32, device=DEVICE)
        w = torch.zeros_like(KF)
        if c_cl != 0.0:
            E_tot.add_((KF * KF).sum(dim=(1, 2, 3)), alpha=c_cl)
            w.add_(KF, alpha=-2.0 * c_cl)
        if c_agg != 0.0:
            E_tot.add_((S_b * S_b).sum(dim=1), alpha=c_agg)
            w.add_(self.M16 * S_b.view(B, nb, 1, 1), alpha=-2.0 * c_agg)
        if c_lin != 0.0:
            E_tot.add_(S_b.sum(dim=1), alpha=c_lin)
            w.add_(self.M16, alpha=-c_lin)

        renyi = None
        if compute_renyi:
            active = S_b > 1e-9
            K2_b = (KF * KF).sum(dim=(2, 3))
            C_p = K2_b / torch.clamp(S_b * S_b, min=1e-18)
            H2 = -torch.log(torch.clamp(C_p, min=1e-12))
            if active.any():
                renyi = (
                    float(C_p[active].mean().item()),
                    float(H2[active].mean().item()),
                    float((H2[active] / math.log(m)).mean().item()),
                    float(active.float().mean().item()),
                )
            else:
                renyi = (1.0, 0.0, 0.0, 0.0)

        # Exact block-level gradient contraction into (B, nb, 4) — only 96 values scattered!
        A01 = (w * q23.unsqueeze(2)).sum(dim=3)  # (B, nb, 4)
        A23 = (w * q01.unsqueeze(3)).sum(dim=2)  # (B, nb, 4)
        gh = torch.stack([
            0.5 * ((A01[:, :, 0] - A01[:, :, 2]) * p1_p + (A01[:, :, 1] - A01[:, :, 3]) * p1_n),
            0.5 * ((A01[:, :, 0] - A01[:, :, 1]) * p0_p + (A01[:, :, 2] - A01[:, :, 3]) * p0_n),
            0.5 * ((A23[:, :, 0] - A23[:, :, 2]) * p3_p + (A23[:, :, 1] - A23[:, :, 3]) * p3_n),
            0.5 * ((A23[:, :, 0] - A23[:, :, 1]) * p2_p + (A23[:, :, 2] - A23[:, :, 3]) * p2_n),
        ], dim=2)  # (B, nb, 4)
        gs = torch.zeros((B, self.n), dtype=torch.float32, device=DEVICE)
        gs.index_add_(1, self.blk_vars_flat, gh.reshape(B, -1))

        # Backward through 2-layer DAG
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
            if "XOR2" in pk:
                xo, i0, i1, xcs, _ = pk["XOR2"]; s0v, s1v = clv["XOR2"]
                go = gs[:, xo].clone(); gs[:, xo] = 0.0; gx = go * xcs.unsqueeze(0)
                gs.index_add_(1, i0, gx * s1v); gs.index_add_(1, i1, gx * s0v)

        return E_tot, gs[:, self.free_t], sigma, renyi


@torch.no_grad()
def run_k4_gpu(dag: FastK4BlockDAG, c_cl: float, c_agg: float, c_lin: float,
               B: int = BATCH, max_steps: int = STEPS, dt: float = DT_MAX, seed: int = 42,
               track_dyn: bool = True):
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
    s = torch.empty((B, dag.d), dtype=torch.float32).uniform_(-0.85, 0.85, generator=gen).to(DEVICE)
    ever = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    ok_s0 = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    first_step_t = torch.full((B,), -1, dtype=torch.int32, device=DEVICE)
    x_saved = torch.zeros((B, dag.n), dtype=torch.int32, device=DEVICE)
    gn_s0_t = None
    cap_hits_t = torch.zeros((), dtype=torch.float32, device=DEVICE)
    dyn_snaps = {}

    for step in range(max_steps):
        if step % 6 == 0 or step == max_steps - 1:
            ok, x_cur = dag.check(s)
            if step == 0:
                ok_s0 = ok.clone()
            newly = ok & (~ever)
            ever |= ok
            first_step_t = torch.where(newly, torch.tensor(step, dtype=torch.int32, device=DEVICE), first_step_t)
            x_saved = torch.where(newly.unsqueeze(1), x_cur, x_saved)

        want_snap = track_dyn and (step in (0, 20, 60))
        _, ds1, sig1, ren1 = dag.eval_mode(s, c_cl, c_agg, c_lin, compute_renyi=want_snap)
        gn1 = torch.sqrt(torch.mean(ds1 * ds1, dim=1, keepdim=True) + 1e-12)
        if step == 0:
            gn_s0_t = gn1.mean()
        if want_snap:
            hA = sig1[:, dag.wA_t].abs(); hB = sig1[:, dag.wB_t].abs()
            dyn_snaps[str(step)] = ((hA < 0.15).float().mean(), (hB < 0.15).float().mean(), ren1)
        raw_dt1 = 0.35 / gn1
        cap_hits_t = cap_hits_t + (raw_dt1 < dt).float().mean()
        dt1 = torch.clamp(raw_dt1, max=dt)
        sm = torch.clamp(s + dt1 * ds1, -1.0, 1.0)
        _, ds2, _, _ = dag.eval_mode(sm, c_cl, c_agg, c_lin, compute_renyi=False)
        gn2 = torch.sqrt(torch.mean(ds2 * ds2, dim=1, keepdim=True) + 1e-12)
        dt2 = torch.minimum(dt1, 0.35 / gn2)
        s = torch.clamp(s + 0.5 * dt2 * (ds1 + ds2), -1.0, 1.0)

    if track_dyn:
        _, _, sig_f, ren_f = dag.eval_mode(s, c_cl, c_agg, c_lin, compute_renyi=True)
        hA = sig_f[:, dag.wA_t].abs(); hB = sig_f[:, dag.wB_t].abs()
        dyn_snaps[str(max_steps)] = ((hA < 0.15).float().mean(), (hB < 0.15).float().mean(), ren_f)

    sync_device()
    gpu_ms = 1000.0 * (time.perf_counter() - t0)
    hits = int(ever.sum().item())
    hits_s0 = int(ok_s0.sum().item())
    hits_grad = int((ever & (~ok_s0)).sum().item())
    first_step = -1
    if hits > 0:
        first_step = int(first_step_t[ever].min().item())
        idx0 = int(torch.nonzero(ever, as_tuple=False)[0].item())
        assert verify_cnf(dag.orig_clauses, x_saved[idx0].cpu().numpy()), "CPU VERIFY FAILED!"
    dyn = {}
    for k_st, (wA_t, wB_t, ren) in dyn_snaps.items():
        dyn[k_st] = dict(
            wA_lt015=float(wA_t.item()), wB_lt015=float(wB_t.item()),
            C_p=ren[0], H2=ren[1], H2_norm=ren[2], active_blk=ren[3],
        )
    return dict(
        hit_rate=hits / B, hits_total=hits, hits_s0=hits_s0, hits_grad=hits_grad,
        first_step=first_step, gpu_ms=round(gpu_ms, 1),
        gn_s0=round(float(gn_s0_t.item()), 6), cap_frac=round(float(cap_hits_t.item()) / max_steps, 4),
        dyn=dyn,
    )


# ---------------------------------------------------------------------------
# 4. EPFL Parser + Frozen GeoElim v2 + Fast Heterogeneous Scale/ERT-off Engine
# ---------------------------------------------------------------------------
def parse_blif_safe(path: str):
    inputs, outputs, gates, lines = [], [], [], []
    with open(path) as f:
        buf = ""
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"): continue
            if s.endswith("\\"): buf += s[:-1] + " "; continue
            lines.append((buf + s).strip()); buf = ""
        if buf.strip(): lines.append(buf.strip())
    cur_gate = None
    for line in lines:
        if line.startswith("."):
            if cur_gate is not None: gates.append(cur_gate); cur_gate = None
            toks = line.split(); kw = toks[0]
            if kw == ".inputs": inputs.extend(toks[1:])
            elif kw == ".outputs": outputs.extend(toks[1:])
            elif kw == ".names": cur_gate = [toks[1:-1], toks[-1], []]
        elif cur_gate is not None:
            toks = line.split()
            cur_gate[2].append(("", int(toks[0])) if len(toks) == 1 else (toks[0], int(toks[1])))
    if cur_gate is not None: gates.append(cur_gate)
    return inputs, outputs, gates


def eval_gate_tt(in_names, cubes):
    k = len(in_names)
    if k == 0: return np.array([cubes[0][1] if cubes else 0], dtype=np.int8)
    if not cubes: return np.zeros(1 << k, dtype=np.int8)
    plane = cubes[0][1]; default = 1 - plane
    tt = np.full(1 << k, default, dtype=np.int8)
    for idx, bits in enumerate(itertools.product((0, 1), repeat=k)):
        for pat, val in cubes:
            ok = True
            for p_ch, b in zip(pat, bits):
                if (p_ch == "0" and b != 0) or (p_ch == "1" and b != 1): ok = False; break
            if ok: tt[idx] = val; break
    return tt


def extract_subcone(inputs, outputs, gates, sel_outputs):
    gate_by_out = {g[1]: g for g in gates}
    input_set = set(inputs); visited = set(); needed_gates = []; needed_inputs = set()
    def dfs(sig):
        if sig in visited: return
        visited.add(sig)
        if sig in input_set: needed_inputs.add(sig); return
        if sig in gate_by_out:
            g = gate_by_out[sig]
            for inp in g[0]: dfs(inp)
            needed_gates.append(g)
    for o in sel_outputs: dfs(o)
    return [x for x in inputs if x in needed_inputs], list(sel_outputs), needed_gates


def simulate_blif(sel_inputs, sel_outputs, needed_gates, in_bits_dict):
    val = dict(in_bits_dict)
    for in_names, out_name, cubes in needed_gates:
        k = len(in_names)
        if k == 0: val[out_name] = cubes[0][1] if cubes else 0; continue
        if not cubes: val[out_name] = 0; continue
        plane = cubes[0][1]; default = 1 - plane
        bits = [val[nm] for nm in in_names]; out_v = default
        for pat, pv in cubes:
            ok = True
            for p_ch, b in zip(pat, bits):
                if (p_ch == "0" and b != 0) or (p_ch == "1" and b != 1): ok = False; break
            if ok: out_v = pv; break
        val[out_name] = out_v
    return val


def blif_cone_to_cnf(sel_inputs, sel_outputs, needed_gates, out_target_dict, max_lut_k=6):
    used_as_in = set()
    for in_names, _, _ in needed_gates: used_as_in.update(in_names)
    var_of = {}; nv = 0
    def get_var(name):
        nonlocal nv
        if name not in var_of: nv += 1; var_of[name] = nv
        return var_of[name]
    for inp in sel_inputs: get_var(inp)
    clauses = []
    for in_names, out_name, cubes in needed_gates:
        k = len(in_names); assert k <= max_lut_k
        tt = eval_gate_tt(in_names, cubes)
        if out_name in out_target_dict and out_name not in used_as_in and k >= 2:
            yv = out_target_dict[out_name]; in_vs = [get_var(nm) for nm in in_names]
            for idx, bits in enumerate(itertools.product((0, 1), repeat=k)):
                if int(tt[idx]) != yv:
                    clauses.append([in_vs[j] if bits[j] == 0 else -in_vs[j] for j in range(k)])
            continue
        ov = get_var(out_name)
        if k == 0:
            clauses.append([ov] if int(tt[0]) == 1 else [-ov])
        elif k == 1:
            iv = get_var(in_names[0]); t0, t1 = int(tt[0]), int(tt[1])
            if t0 == 0 and t1 == 0: clauses.append([-ov])
            elif t0 == 1 and t1 == 1: clauses.append([ov])
            elif t0 == 0 and t1 == 1: clauses.extend([[-ov, iv], [ov, -iv]])
            else: clauses.extend([[-ov, -iv], [ov, iv]])
        elif k == 2:
            a, b = get_var(in_names[0]), get_var(in_names[1]); s = int(tt.sum())
            if s == 0: clauses.append([-ov])
            elif s == 4: clauses.append([ov])
            elif s == 1:
                idx1 = int(np.where(tt == 1)[0][0]); b0, b1 = (idx1 >> 1) & 1, idx1 & 1
                la = a if b0 == 1 else -a; lb = b if b1 == 1 else -b
                clauses.extend([[-ov, la], [-ov, lb], [ov, -la, -lb]])
            elif s == 3:
                idx0 = int(np.where(tt == 0)[0][0]); b0, b1 = (idx0 >> 1) & 1, idx0 & 1
                la = a if b0 == 0 else -a; lb = b if b1 == 0 else -b
                clauses.extend([[ov, -la], [ov, -lb], [-ov, la, lb]])
            else:
                for idx, (b0, b1) in enumerate(itertools.product((0, 1), repeat=2)):
                    bo = 1 - int(tt[idx])
                    clauses.append([ov if bo == 0 else -ov, a if b0 == 0 else -a, b if b1 == 0 else -b])
        else:
            in_vs = [get_var(nm) for nm in in_names]; emitted_maj = False
            if k == 3 and int(tt.sum()) == 4:
                for p0, p1, p2 in itertools.product((0, 1), repeat=3):
                    ok_m = True
                    for idx, (b0, b1, b2) in enumerate(itertools.product((0, 1), repeat=3)):
                        if int(tt[idx]) != (1 if ((b0 ^ p0) + (b1 ^ p1) + (b2 ^ p2) >= 2) else 0):
                            ok_m = False; break
                    if ok_m:
                        la = in_vs[0] if p0 == 0 else -in_vs[0]
                        lb = in_vs[1] if p1 == 0 else -in_vs[1]
                        lc = in_vs[2] if p2 == 0 else -in_vs[2]
                        clauses.extend([[-ov, la, lb], [-ov, la, lc], [-ov, lb, lc],
                                        [ov, -la, -lb], [ov, -la, -lc], [ov, -lb, -lc]])
                        emitted_maj = True; break
            if not emitted_maj:
                for idx, bits in enumerate(itertools.product((0, 1), repeat=k)):
                    bo = 1 - int(tt[idx])
                    clauses.append([ov if bo == 0 else -ov] + [in_vs[j] if bits[j] == 0 else -in_vs[j] for j in range(k)])
        if out_name in out_target_dict:
            yv = out_target_dict[out_name]; clauses.append([ov] if yv == 1 else [-ov])
    return nv, clauses, var_of


def _unit_prop(n, clauses):
    fixed, cur = {}, [list(c) for c in clauses]
    while True:
        ch, nxt = False, []
        for cl in cur:
            sat, rem = False, []
            for l in cl:
                v = abs(l) - 1
                if v in fixed:
                    if (l > 0 and fixed[v] == 1) or (l < 0 and fixed[v] == 0): sat = True; break
                else: rem.append(l)
            if sat: continue
            if not rem: return False, {}, []
            if len(rem) == 1:
                u = rem[0]; uv = abs(u) - 1; uval = 1 if u > 0 else 0
                if uv in fixed and fixed[uv] != uval: return False, {}, []
                fixed[uv] = uval; ch = True
            else: nxt.append(rem)
        cur = nxt
        if not ch: break
    return True, fixed, cur


def extract_all_structures(n, clauses, max_xor_len=4):
    ok, fixed, cur = _unit_prop(n, clauses)
    if not ok: return False, {}, [], [], []
    uq_sets, seen = [], set()
    for cl in cur:
        ls = sorted(set(cl), key=lambda l: (abs(l), l))
        if len({abs(l) for l in ls}) != len(ls): continue
        fs = frozenset(ls)
        if fs not in seen: seen.add(fs); uq_sets.append(fs)
    ci_map = {fs: i for i, fs in enumerate(uq_sets)}
    uq_clauses = [list(fs) for fs in uq_sets]
    by_vars, pos_p = defaultdict(list), defaultdict(list)
    for i, fs in enumerate(uq_sets):
        by_vars[tuple(sorted(abs(l) - 1 for l in fs))].append(i)
        if len(fs) == 3:
            ls = list(fs)
            for j in range(3):
                r = sorted([ls[k] for k in range(3) if k != j])
                pos_p[ls[j]].append((r[0], r[1], i))
    nl_gates, seen_nl = [], set()
    for i, fs in enumerate(uq_sets):
        if len(fs) != 3: continue
        ls = list(fs)
        for pi in range(3):
            ol = ls[pi]
            if ol < 0 or (ol - 1) in seen_nl: continue
            ot = [ls[j] for j in range(3) if j != pi]
            la, lb = -ot[0], -ot[1]
            c1, c2 = frozenset([-ol, la]), frozenset([-ol, lb])
            if c1 in ci_map and c2 in ci_map:
                nl_gates.append((MixedNode("AND", ol - 1, [abs(la)-1, abs(lb)-1], [1.0 if la>0 else -1.0, 1.0 if lb>0 else -1.0]), {i, ci_map[c1], ci_map[c2]}))
                seen_nl.add(ol - 1); break
    for ov in range(n):
        if ov in seen_nl: continue
        op, on = ov + 1, -(ov + 1); npairs = pos_p.get(on, [])
        if len(npairs) < 3: continue
        adj = defaultdict(set)
        for u, v, _ in npairs: adj[u].add(v); adj[v].add(u)
        found = False
        for la in list(adj.keys()):
            if found: break
            for lb in adj[la]:
                if lb <= la or found: continue
                for lc in (adj[la] & adj[lb]):
                    if lc <= lb: continue
                    if len({abs(la), abs(lb), abs(lc)}) != 3: continue
                    req = [frozenset([on, la, lb]), frozenset([on, la, lc]), frozenset([on, lb, lc]),
                           frozenset([op, -la, -lb]), frozenset([op, -la, -lc]), frozenset([op, -lb, -lc])]
                    if all(c in ci_map for c in req):
                        nl_gates.append((MixedNode("MAJ", ov, [abs(la)-1, abs(lb)-1, abs(lc)-1], [1.0 if la>0 else -1.0, 1.0 if lb>0 else -1.0, 1.0 if lc>0 else -1.0]), {ci_map[c] for c in req}))
                        seen_nl.add(ov); found = True; break
    xor_eqs, seen_xor = [], set()
    for vt, idxs in by_vars.items():
        k = len(vt)
        if k < 2 or k > max_xor_len or len(idxs) < (1 << (k - 1)): continue
        fb = {0: {}, 1: {}}
        for i in idxs:
            lm = {abs(l) - 1: (0 if l > 0 else 1) for l in uq_sets[i]}
            bits = tuple(lm[v] for v in vt); fb[sum(bits) % 2][bits] = i
        for bp in (0, 1):
            if len(fb[bp]) == (1 << (k - 1)):
                rhs = 1 - bp; key = (vt, rhs)
                if key not in seen_xor: seen_xor.add(key); xor_eqs.append((vt, rhs, set(fb[bp].values())))
    return True, fixed, nl_gates, xor_eqs, uq_clauses


def _toposort_nodes(nodes):
    if not nodes: return []
    om = {g.out: g for g in nodes}; vis, lv = set(), {}
    def dfs(v):
        if v in lv: return lv[v]
        if v not in om: return -1
        if v in vis: raise RuntimeError("Cycle")
        vis.add(v); g = om[v]
        d = 1 + max((dfs(u) for u in g.inputs), default=-1)
        vis.remove(v); lv[v] = d; return d
    for g in nodes: dfs(g.out)
    mx = max(lv.values()) + 1; out = [[] for _ in range(mx)]
    for g in nodes: out[lv[g.out]].append(g)
    return out


def eval_static_geo(n, lvls, fvars, cmap, rem_clauses):
    d = len(fvars)
    if d == 0: return dict(d_free=0, log10_J_min=0.0, static_dead_frac=0.0)
    fidx = {v: i for i, v in enumerate(fvars)}
    v_arr = np.zeros(n, dtype=np.float64); v_arr[fvars] = 1.0 / 3.0
    for u in cmap: v_arr[u] = 1.0
    J = np.zeros((n, d), dtype=np.float64)
    for v, i in fidx.items(): J[v, i] = 1.0
    for lv in lvls:
        for g in lv:
            o, ins = g.out, g.inputs
            if g.kind == "AND":
                a, b = ins[0], ins[1]; va, vb = v_arr[a], v_arr[b]
                v_arr[o] = 0.25 * (1.0 + va + vb + va * vb)
                J[o] = 0.25 * (1.0 + vb) * J[a] + 0.25 * (1.0 + va) * J[b]
            elif g.kind == "MAJ":
                a, b, c = ins[0], ins[1], ins[2]; va, vb, vc = v_arr[a], v_arr[b], v_arr[c]
                v_arr[o] = 0.25 * (va + vb + vc + va * vb * vc)
                J[o] = 0.25 * (1.0 + vb * vc) * J[a] + 0.25 * (1.0 + va * vc) * J[b] + 0.25 * (1.0 + va * vb) * J[c]
            elif g.kind == "XOR":
                iv = np.array([v_arr[u] for u in ins], dtype=np.float64); pv = float(np.prod(iv))
                v_arr[o] = pv; k = len(ins)
                pre = np.ones(k); suf = np.ones(k)
                for j in range(1, k): pre[j] = pre[j - 1] * iv[j - 1]
                for j in range(k - 2, -1, -1): suf[j] = suf[j + 1] * iv[j + 1]
                acc = np.zeros(d, dtype=np.float64)
                for j, u in enumerate(ins): acc += (pre[j] * suf[j]) * J[u]
                J[o] = acc
    E = np.zeros(d, dtype=np.float64)
    for cl in rem_clauses:
        vs = [abs(l) - 1 for l in cl]; k = len(vs); csc = 2.0 ** (-2 * k)
        fv = np.array([1.0 + v_arr[u] for u in vs], dtype=np.float64)
        pre = np.ones(k); suf = np.ones(k)
        for j in range(1, k): pre[j] = pre[j - 1] * fv[j - 1]
        for j in range(k - 2, -1, -1): suf[j] = suf[j + 1] * fv[j + 1]
        for j, u in enumerate(vs): E += (csc * pre[j] * suf[j]) * J[u]
    lE = np.log10(np.maximum(E, 1e-30))
    return dict(d_free=d, log10_J_min=float(np.min(lE)), static_dead_frac=float(np.mean(E < 1e-8)))


def compile_geo_elim_v2(n, clauses, K_lin=8, tau_J=-2.5):
    ok, fixed, nl_gates, xor_eqs, uq_clauses = extract_all_structures(n, clauses, max_xor_len=4)
    if not ok: return False, [], [], {}, [], {}
    vm_all = (1 << n) - 1; nl_out_set = {g.out for g, _ in nl_gates}
    orig_xm = []
    for vs, rhs, cis in xor_eqs:
        m = (rhs & 1) << n
        for v in vs: m ^= (1 << v)
        orig_xm.append((m, cis))
    pivots = [(v, (val << n) | (1 << v)) for v, val in fixed.items()]
    rows = [m for m, _ in orig_xm if m != 0]
    while rows:
        clean = []
        for r in rows:
            if r == 0: continue
            if (r & vm_all) == 0: return False, [], [], {}, [], {}
            clean.append(r)
        rows = clean
        if not rows: break
        rows.sort(key=lambda r: bin(r & vm_all).count("1"))
        chosen = None
        for r_idx, cr in enumerate(rows):
            if bin(cr & vm_all).count("1") - 1 > K_lin: break
            vm = cr & vm_all; cv = [v for v in range(n) if (vm >> v) & 1]
            cv.sort(key=lambda v: (1 if v in nl_out_set else 0,
                                   sum(1 for _, pm in pivots if (pm >> v) & 1) * 3 + sum(1 for r in rows if (r >> v) & 1)))
            for pv in cv:
                if all(bin((pm ^ cr) & vm_all).count("1") - 1 <= K_lin for _, pm in pivots if (pm >> pv) & 1):
                    chosen = (r_idx, cr, pv); break
            if chosen is not None: break
        if chosen is None: break
        r_idx, pr, pv = chosen; rows.pop(r_idx)
        for i in range(len(rows)):
            if (rows[i] >> pv) & 1: rows[i] ^= pr
        for i in range(len(pivots)):
            p0, pm = pivots[i]
            if (pm >> pv) & 1: pivots[i] = (p0, pm ^ pr)
        pivots.append((pv, pr))
    const_map, xor_nodes = {}, []
    pset = {p for p, _ in pivots}; base_free = [v for v in range(n) if v not in pset]
    for pv, pm in pivots:
        rhs = (pm >> n) & 1; ivs = [v for v in base_free if (pm >> v) & 1]
        if not ivs: const_map[pv] = rhs
        else: xor_nodes.append(MixedNode("XOR", pv, ivs, [1.0] * len(ivs), 1.0 if rhs == 0 else -1.0))
    cons_x = set()
    for m, cis in orig_xm:
        cm = m
        for pv, pm in pivots:
            if (cm >> pv) & 1: cm ^= pm
        if cm == 0: cons_x |= cis
        elif (cm & vm_all) == 0: return False, [], [], {}, [], {}
    def _build_rem(cons_set):
        out = []
        for i, cl in enumerate(uq_clauses):
            if i in cons_set: continue
            sat, ncl = False, []
            for l in cl:
                v = abs(l) - 1
                if v in const_map:
                    if (l > 0 and const_map[v] == 1) or (l < 0 and const_map[v] == 0): sat = True; break
                else: ncl.append(l)
            if sat: continue
            if not ncl: return None
            out.append(ncl)
        return out
    cur_nodes = list(xor_nodes); cur_cons = set(cons_x); cur_free = list(base_free)
    cur_rem = _build_rem(cur_cons)
    if cur_rem is None: return False, [], [], {}, [], {}
    cur_lvls = _toposort_nodes(cur_nodes)
    cur_geo = eval_static_geo(n, cur_lvls, cur_free, const_map, cur_rem)
    cf_set = set(cur_free)
    avail = [(g, cis) for g, cis in nl_gates if (g.out in cf_set) and not (cis & cur_cons)]
    abo = {g.out: g for g, _ in avail}; ndep = {}
    def _d(v, s):
        if v in ndep: return ndep[v]
        if v not in abo or v in s: return 0
        s.add(v); dd = 1 + max((_d(u, s) for u in abo[v].inputs), default=0); s.remove(v); ndep[v] = dd; return dd
    avail.sort(key=lambda gc: (_d(gc[0].out, set()), len(gc[0].inputs), gc[0].out))
    out_set = {g.out for g in cur_nodes}
    reach = defaultdict(set)
    for g in cur_nodes:
        for u in g.inputs: reach[g.out].add(u); reach[g.out] |= reach[u]
    for g, cis in avail:
        if g.out in out_set or (cis & cur_cons) or any(g.out in reach[u] or u == g.out for u in g.inputs):
            continue
        tn = cur_nodes + [g]; tc = cur_cons | cis; tf = [v for v in cur_free if v != g.out]
        tr = _build_rem(tc)
        if tr is None: continue
        try: tl = _toposort_nodes(tn)
        except RuntimeError: continue
        tg = eval_static_geo(n, tl, tf, const_map, tr)
        if tg["static_dead_frac"] == 0.0 and tg["log10_J_min"] >= tau_J:
            cur_nodes, cur_cons, cur_free, cur_rem, cur_lvls, cur_geo = tn, tc, tf, tr, tl, tg
            out_set.add(g.out)
            for u in g.inputs: reach[g.out].add(u); reach[g.out] |= reach[u]
            for ov in list(reach.keys()):
                if g.out in reach[ov]: reach[ov] |= reach[g.out]
    return True, cur_lvls, cur_free, const_map, cur_rem, cur_geo


def extract_all_canonical_blocks(rem_clauses, max_k=7):
    by_vars = defaultdict(dict)
    for idx, cl in enumerate(rem_clauses):
        vs = tuple(sorted(abs(l) - 1 for l in cl))
        if len(vs) != len(cl): continue
        lm = {abs(l) - 1: (1 if l > 0 else -1) for l in cl}
        fv = tuple(lm[v] for v in vs)
        if fv not in by_vars[vs]: by_vars[vs][fv] = idx
    blks = []
    for vt, fv_map in sorted(by_vars.items()):
        k = len(vt); m = len(fv_map)
        if k < 2 or k > max_k or m < 2: continue
        cidxs = [fv_map[fv] for fv in sorted(fv_map.keys())]
        blks.append((vt, cidxs, k, m))
    return blks


class FastEPFLMechanismsDAG:
    """
    Fast heterogeneous EPFL MixedDAG supporting per-block scaling controls (M1),
    globally fixed weights (M7, ERT off everywhere), and Rényi-2 entropy tracking.
    """
    def __init__(self, n, orig_clauses, lvls, fvars, cmap, rem_clauses, canon_blks):
        self.n, self.orig_clauses = n, orig_clauses
        self.lvls, self.fvars, self.cmap, self.rem_clauses = lvls, fvars, cmap, rem_clauses
        self.d = len(fvars)
        self.canon_blks = canon_blks
        self.free_t = torch.tensor(fvars, dtype=torch.long, device=DEVICE)
        cs = np.ones(n, dtype=np.float32); cb = np.zeros(n, dtype=np.int32)
        for v, val in cmap.items(): cb[v] = val; cs[v] = 1.0 if val == 0 else -1.0
        self.const_sigma = torch.tensor(cs, dtype=torch.float32, device=DEVICE)
        self.const_bits = torch.tensor(cb, dtype=torch.int32, device=DEVICE)

        self.gpu_levels = []
        for lv in lvls:
            pk = {}
            ands = [g for g in lv if g.kind == "AND"]
            majs = [g for g in lv if g.kind == "MAJ"]
            x1s  = [g for g in lv if g.kind == "XOR" and len(g.inputs) == 1]
            x2s  = [g for g in lv if g.kind == "XOR" and len(g.inputs) == 2]
            xks  = [g for g in lv if g.kind == "XOR" and len(g.inputs) >= 3]
            if ands:
                pk["AND"] = tuple(torch.tensor(arr, dtype=dt, device=DEVICE) for arr, dt in [
                    ([g.out for g in ands], torch.long), ([g.inputs[0] for g in ands], torch.long),
                    ([g.inputs[1] for g in ands], torch.long), ([g.input_signs[0] for g in ands], torch.float32),
                    ([g.input_signs[1] for g in ands], torch.float32),
                ])
            if majs:
                pk["MAJ"] = tuple(torch.tensor(arr, dtype=dt, device=DEVICE) for arr, dt in [
                    ([g.out for g in majs], torch.long), ([g.inputs[0] for g in majs], torch.long),
                    ([g.inputs[1] for g in majs], torch.long), ([g.inputs[2] for g in majs], torch.long),
                    ([g.input_signs[0] for g in majs], torch.float32), ([g.input_signs[1] for g in majs], torch.float32),
                    ([g.input_signs[2] for g in majs], torch.float32),
                ])
            if x1s:
                xcs = np.array([g.const_sign for g in x1s], dtype=np.float32)
                pk["XOR1"] = (
                    torch.tensor([g.out for g in x1s], dtype=torch.long, device=DEVICE),
                    torch.tensor([g.inputs[0] for g in x1s], dtype=torch.long, device=DEVICE),
                    torch.tensor(xcs, dtype=torch.float32, device=DEVICE),
                    torch.tensor((xcs < 0).astype(np.int32), dtype=torch.int32, device=DEVICE),
                )
            if x2s:
                xcs = np.array([g.const_sign for g in x2s], dtype=np.float32)
                pk["XOR2"] = (
                    torch.tensor([g.out for g in x2s], dtype=torch.long, device=DEVICE),
                    torch.tensor([g.inputs[0] for g in x2s], dtype=torch.long, device=DEVICE),
                    torch.tensor([g.inputs[1] for g in x2s], dtype=torch.long, device=DEVICE),
                    torch.tensor(xcs, dtype=torch.float32, device=DEVICE),
                    torch.tensor((xcs < 0).astype(np.int32), dtype=torch.int32, device=DEVICE),
                )
            if xks:
                mk = max(len(g.inputs) for g in xks); G = len(xks)
                xo = np.array([g.out for g in xks], dtype=np.int64)
                xcs = np.array([g.const_sign for g in xks], dtype=np.float32)
                xcb = (xcs < 0).astype(np.int32)
                xi = np.zeros((G, mk), dtype=np.int64); xm = np.zeros((G, mk), dtype=np.bool_)
                for r, g in enumerate(xks):
                    for p, iv in enumerate(g.inputs): xi[r, p] = iv; xm[r, p] = True
                xi_t = torch.tensor(xi, dtype=torch.long, device=DEVICE)
                xm_t = torch.tensor(xm, dtype=torch.bool, device=DEVICE)
                pk["XORK"] = (
                    torch.tensor(xo, dtype=torch.long, device=DEVICE),
                    xi_t, xm_t, xm_t.to(torch.float32), xi_t.reshape(-1),
                    torch.tensor(xcs, dtype=torch.float32, device=DEVICE),
                    torch.tensor(xcb, dtype=torch.int32, device=DEVICE), G, mk,
                )
            self.gpu_levels.append(pk)

        # Separate canonical block clauses vs ungrouped other clauses
        blk_cidx_set = set()
        blk_cls, blk_c2b, cl_m_scale = [], [], []
        blk_m_arr, blk_k_arr = [], []
        for bi, (_, cidxs, k_b, m_b) in enumerate(canon_blks):
            blk_m_arr.append(float(m_b)); blk_k_arr.append(float(k_b))
            for ci in cidxs:
                blk_cidx_set.add(ci); blk_cls.append(rem_clauses[ci])
                blk_c2b.append(bi); cl_m_scale.append(float(m_b))
        oth_cls = [rem_clauses[i] for i in range(len(rem_clauses)) if i not in blk_cidx_set]

        self.blk_pack = self._pack_group(blk_cls, blk_c2b, len(canon_blks))
        self.oth_pack = self._pack_group(oth_cls, [], 0)
        self.cl_m_t = torch.tensor(cl_m_scale, dtype=torch.float32, device=DEVICE)
        self.blk_m_t = torch.tensor(blk_m_arr, dtype=torch.float32, device=DEVICE)
        self.blk_inv_m_t = 1.0 / torch.clamp(self.blk_m_t, min=1.0)
        self.blk_log_m_t = torch.log(torch.clamp(self.blk_m_t, min=2.0))
        self.blk_inv2k_t = torch.tensor([2.0 ** (-kb) for kb in blk_k_arr], dtype=torch.float32, device=DEVICE)

        w_blk = sorted({v for vt, _, _, _ in canon_blks for v in vt})
        self.w_blk_t = torch.tensor(w_blk, dtype=torch.long, device=DEVICE) if w_blk else None

        mo, ko = len(orig_clauses), max(len(c) for c in orig_clauses)
        ov = np.zeros((mo, ko), dtype=np.int64); os_ = np.zeros((mo, ko), dtype=np.int8)
        for i, cl in enumerate(orig_clauses):
            for j, l in enumerate(cl): ov[i, j] = abs(l) - 1; os_[i, j] = 1 if l > 0 else -1
        self.orig_v = torch.tensor(ov, dtype=torch.long, device=DEVICE)
        self.orig_s = torch.tensor(os_.astype(np.int32), dtype=torch.int32, device=DEVICE)
        rm, rk = len(rem_clauses), max((len(c) for c in rem_clauses), default=1)
        rv = np.zeros((rm, rk), dtype=np.int64); rs = np.zeros((rm, rk), dtype=np.int8)
        for i, cl in enumerate(rem_clauses):
            for j, l in enumerate(cl): rv[i, j] = abs(l) - 1; rs[i, j] = 1 if l > 0 else -1
        self.rem_v_all = torch.tensor(rv, dtype=torch.long, device=DEVICE)
        self.rem_s_i8_all = torch.tensor(rs.astype(np.int32), dtype=torch.int32, device=DEVICE)

    def _pack_group(self, cls, c2b, n_blk):
        m = len(cls); k = max((len(c) for c in cls), default=1)
        if m == 0: return dict(m=0, k=0, n_blk=0)
        va = np.zeros((m, k), dtype=np.int64); sa = np.zeros((m, k), dtype=np.float32); sca = np.ones(m, dtype=np.float32)
        scatter = np.zeros((m * k, self.n), dtype=np.float32)
        for i, cl in enumerate(cls):
            sca[i] = 2.0 ** (-len(cl))
            for j, l in enumerate(cl):
                v = abs(l) - 1; sg = 1.0 if l > 0 else -1.0
                va[i, j] = v; sa[i, j] = sg; scatter[i * k + j, v] = sg
        blk_mat = None
        if n_blk > 0 and c2b:
            bm = np.zeros((m, n_blk), dtype=np.float32)
            for i, bi in enumerate(c2b): bm[i, bi] = 1.0
            blk_mat = torch.tensor(bm, dtype=torch.float32, device=DEVICE)
        cv_t = torch.tensor(va, dtype=torch.long, device=DEVICE)
        return dict(
            m=m, k=k, n_blk=n_blk,
            cv=cv_t, cv_flat=cv_t.reshape(-1),
            cs=torch.tensor(sa, dtype=torch.float32, device=DEVICE),
            csc=torch.tensor(sca, dtype=torch.float32, device=DEVICE),
            c2b=torch.tensor(c2b, dtype=torch.long, device=DEVICE) if c2b else None,
            blk_mat=blk_mat,
            scatter_mat=torch.tensor(scatter, dtype=torch.float32, device=DEVICE) if DEVICE.type == "cuda" else None,
        )

    @torch.no_grad()
    def forward_wires(self, s_free):
        B = s_free.shape[0]
        sigma = self.const_sigma.unsqueeze(0).expand(B, self.n).clone()
        if self.d > 0: sigma[:, self.free_t] = s_free
        caches = []
        for pk in self.gpu_levels:
            clv = {}
            if "AND" in pk:
                o, i0, i1, s0, s1 = pk["AND"]
                ta, tb = -s0 * sigma[:, i0], -s1 * sigma[:, i1]
                sigma[:, o] = 0.5 * (1.0 - ta - tb - ta * tb); clv["AND"] = (ta, tb)
            if "MAJ" in pk:
                o, i0, i1, i2, s0, s1, s2 = pk["MAJ"]
                ta, tb, tc = -s0 * sigma[:, i0], -s1 * sigma[:, i1], -s2 * sigma[:, i2]
                sigma[:, o] = -0.5 * (ta + tb + tc - ta * tb * tc); clv["MAJ"] = (ta, tb, tc)
            if "XOR1" in pk:
                xo, i0, xcs, _ = pk["XOR1"]; sigma[:, xo] = xcs.unsqueeze(0) * sigma[:, i0]
            if "XOR2" in pk:
                xo, i0, i1, xcs, _ = pk["XOR2"]; s0v, s1v = sigma[:, i0], sigma[:, i1]
                sigma[:, xo] = xcs.unsqueeze(0) * s0v * s1v; clv["XOR2"] = (s0v, s1v)
            if "XORK" in pk:
                xo, xi, xm, _, _, xcs, _, _, _ = pk["XORK"]
                vals = torch.where(xm.unsqueeze(0), sigma[:, xi], torch.ones(1, device=DEVICE))
                sigma[:, xo] = xcs.unsqueeze(0) * vals.prod(dim=2); clv["XORK"] = vals
            caches.append(clv)
        return sigma, caches

    @torch.no_grad()
    def check_bits(self, x_free_bits):
        B = x_free_bits.shape[0]
        x = self.const_bits.unsqueeze(0).expand(B, self.n).clone()
        if self.d > 0: x[:, self.free_t] = x_free_bits
        for pk in self.gpu_levels:
            if "AND" in pk:
                o, i0, i1, s0, s1 = pk["AND"]
                x[:, o] = torch.where(s0 > 0, x[:, i0], 1 - x[:, i0]) & torch.where(s1 > 0, x[:, i1], 1 - x[:, i1])
            if "MAJ" in pk:
                o, i0, i1, i2, s0, s1, s2 = pk["MAJ"]
                x[:, o] = ((torch.where(s0 > 0, x[:, i0], 1 - x[:, i0]) + torch.where(s1 > 0, x[:, i1], 1 - x[:, i1]) + torch.where(s2 > 0, x[:, i2], 1 - x[:, i2])) >= 2).to(torch.int32)
            if "XOR1" in pk:
                xo, i0, _, xcb = pk["XOR1"]; x[:, xo] = x[:, i0] ^ xcb.unsqueeze(0)
            if "XOR2" in pk:
                xo, i0, i1, _, xcb = pk["XOR2"]; x[:, xo] = x[:, i0] ^ x[:, i1] ^ xcb.unsqueeze(0)
            if "XORK" in pk:
                xo, xi, xm, _, _, _, xcb, _, _ = pk["XORK"]
                xv_in = x[:, xi] * xm.unsqueeze(0).to(torch.int32)
                x[:, xo] = (xv_in.sum(dim=2).to(torch.int32) + xcb.unsqueeze(0)) & 1
        rv = x[:, self.rem_v_all]
        ok_rem = (((self.rem_s_i8_all.unsqueeze(0) > 0) & (rv == 1)) | ((self.rem_s_i8_all.unsqueeze(0) < 0) & (rv == 0))).any(dim=2).all(dim=1)
        return ok_rem, x

    @torch.no_grad()
    def check(self, s_free):
        return self.check_bits((s_free < 0.0).to(torch.int32))

    @torch.no_grad()
    def _eval_pack(self, pk, mode: str, sigma, a_slice, scale_1d, gs, E_tot, v_sq_out, compute_renyi=False):
        m = pk["m"]
        if m == 0: return None
        B = sigma.shape[0]; k = pk["k"]
        factors = 1.0 + pk["cs"].unsqueeze(0) * sigma[:, pk["cv"]]
        K = pk["csc"].unsqueeze(0) * factors.prod(dim=2)
        renyi = None
        if compute_renyi and pk["n_blk"] > 0:
            S_b_r = torch.mm(K, pk["blk_mat"])
            K2_b = torch.mm(K * K, pk["blk_mat"])
            active = S_b_r > 1e-9
            C_p = K2_b / torch.clamp(S_b_r * S_b_r, min=1e-18)
            H2 = -torch.log(torch.clamp(C_p, min=1e-12))
            H2n = H2 / self.blk_log_m_t.unsqueeze(0)
            if active.any():
                renyi = (float(C_p[active].mean().item()), float(H2[active].mean().item()), float(H2n[active].mean().item()))
            else:
                renyi = (1.0, 0.0, 0.0)

        if mode == "sq_cl":
            w_eff = a_slice if scale_1d is None else (a_slice * scale_1d.unsqueeze(0))
            K2 = K * K
            E_tot.add_((w_eff * K2).sum(dim=1))
            if v_sq_out is not None: v_sq_out.append(K2)
            bw = -2.0 * pk["csc"].unsqueeze(0) * w_eff * K
        else:
            c2b = pk["c2b"]
            S_b = torch.mm(K, pk["blk_mat"])
            w_eff = a_slice if scale_1d is None else (a_slice * scale_1d.unsqueeze(0))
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
        for j in range(1, k): pref[j] = pref[j - 1] * fs[j - 1]
        suff = [None] * k; suff[k - 1] = torch.ones((B, m), dtype=torch.float32, device=DEVICE)
        for j in range(k - 2, -1, -1): suff[j] = suff[j + 1] * fs[j + 1]
        d_raw = torch.stack([bw * (pref[j] * suff[j]) for j in range(k)], dim=2)
        if pk["scatter_mat"] is not None:
            gs.addmm_(d_raw.reshape(B, -1), pk["scatter_mat"])
        else:
            gs.index_add_(1, pk["cv_flat"], (d_raw * pk["cs"].unsqueeze(0)).reshape(B, -1))
        return renyi

    def parse_policy(self, pol: str):
        use_ert = not pol.endswith("_noert")
        base = pol[:-6] if not use_ert else pol
        if base == "sq_cl":           return "sq_cl",   None,               use_ert
        if base == "m_sq_cl":         return "sq_cl",   self.cl_m_t,        use_ert
        if base == "sq_agg":          return "sq_agg",  None,               use_ert
        if base == "sq_agg_div_m":    return "sq_agg",  self.blk_inv_m_t,   use_ert
        if base == "lin_agg":         return "lin_agg", None,               use_ert
        if base == "lin_agg_div_2k":  return "lin_agg", self.blk_inv2k_t,   use_ert
        raise ValueError(pol)

    @torch.no_grad()
    def eval_policy(self, pol: str, s_free, a_oth, compute_renyi=False):
        B = s_free.shape[0]
        mode, scale_1d, _ = self.parse_policy(pol)
        sigma, caches = self.forward_wires(s_free)
        gs = torch.zeros((B, self.n), dtype=torch.float32, device=DEVICE)
        E_tot = torch.zeros(B, dtype=torch.float32, device=DEVICE)
        renyi = None
        if self.blk_pack["m"] > 0:
            nw = self.blk_pack["m"] if mode == "sq_cl" else self.blk_pack["n_blk"]
            ones_blk = torch.ones((B, nw), dtype=torch.float32, device=DEVICE)
            renyi = self._eval_pack(self.blk_pack, mode, sigma, ones_blk, scale_1d, gs, E_tot, None, compute_renyi=compute_renyi)
        v_sq_oth = []
        if self.oth_pack["m"] > 0:
            self._eval_pack(self.oth_pack, "sq_cl", sigma, a_oth, None, gs, E_tot, v_sq_oth, compute_renyi=False)

        for il in range(len(self.gpu_levels) - 1, -1, -1):
            pk, clv = self.gpu_levels[il], caches[il]
            if "AND" in pk:
                o, i0, i1, s0, s1 = pk["AND"]; ta, tb = clv["AND"]
                go = gs[:, o].clone(); gs[:, o] = 0.0
                gs.index_add_(1, i0, go * (0.5 * s0 * (1.0 + tb))); gs.index_add_(1, i1, go * (0.5 * s1 * (1.0 + ta)))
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
                # Fast explicit O(mk) prefix/suffix loop (no slow CUDA cumprod!)
                vs_l = [vals[:, :, j] for j in range(mk)]
                pr = [None] * mk; pr[0] = torch.ones((B, G), dtype=torch.float32, device=DEVICE)
                for j in range(1, mk): pr[j] = pr[j - 1] * vs_l[j - 1]
                sf = [None] * mk; sf[mk - 1] = torch.ones((B, G), dtype=torch.float32, device=DEVICE)
                for j in range(mk - 2, -1, -1): sf[j] = sf[j + 1] * vs_l[j + 1]
                gx = go * xcs.unsqueeze(0)
                deriv = torch.stack([gx * pr[j] * sf[j] for j in range(mk)], dim=2) * xm_f.unsqueeze(0)
                gs.index_add_(1, xi_flat, deriv.reshape(B, -1))

        V_oth = v_sq_oth[0] if v_sq_oth else torch.zeros((B, 0), device=DEVICE)
        return E_tot, V_oth, gs[:, self.free_t], sigma, renyi


@torch.no_grad()
def run_epfl_policy_gpu(dag: FastEPFLMechanismsDAG, pol: str, B: int = BATCH, max_steps: int = STEPS, dt: float = DT_MAX, seed: int = 42):
    _, _, use_ert = dag.parse_policy(pol)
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
    dyn_snaps = {}

    for step in range(max_steps):
        if step % 6 == 0 or step == max_steps - 1:
            ok, x_cur = dag.check(s)
            if step == 0: ok_s0 = ok.clone()
            newly = ok & (~ever)
            ever |= ok
            first_step_t = torch.where(newly, torch.tensor(step, dtype=torch.int32, device=DEVICE), first_step_t)
            x_saved = torch.where(newly.unsqueeze(1), x_cur, x_saved)

        a1 = torch.exp(torch.clamp(u_oth, -25.0, 18.0)) if (use_ert and m_oth > 0) else ones_oth
        want_snap = step in (0, 20, 60)
        _, V1, ds1, sig1, ren1 = dag.eval_policy(pol, s, a1, compute_renyi=want_snap)
        gn1 = torch.sqrt(torch.mean(ds1 * ds1, dim=1, keepdim=True) + 1e-12)
        if step == 0: gn_s0_t = gn1.mean()
        if want_snap and dag.w_blk_t is not None and ren1 is not None:
            hv = sig1[:, dag.w_blk_t].abs()
            dyn_snaps[str(step)] = ((hv < 0.15).float().mean(), ren1)
        raw_dt1 = 0.35 / gn1
        cap_hits_t = cap_hits_t + (raw_dt1 < dt).float().mean()
        dt1 = torch.clamp(raw_dt1, max=dt)
        sm = torch.clamp(s + dt1 * ds1, -1.0, 1.0)
        if use_ert and m_oth > 0:
            um = torch.clamp(u_oth + dt1 * V1, -25.0, 18.0)
            a2 = torch.exp(um)
        else:
            a2 = a1
        _, V2, ds2, _, _ = dag.eval_policy(pol, sm, a2, compute_renyi=False)
        gn2 = torch.sqrt(torch.mean(ds2 * ds2, dim=1, keepdim=True) + 1e-12)
        dt2 = torch.minimum(dt1, 0.35 / gn2)
        s = torch.clamp(s + 0.5 * dt2 * (ds1 + ds2), -1.0, 1.0)
        if use_ert and m_oth > 0:
            u_oth = torch.clamp(u_oth + 0.5 * dt2 * (V1 + V2), -25.0, 18.0)

    a_f = torch.exp(torch.clamp(u_oth, -25.0, 18.0)) if (use_ert and m_oth > 0) else ones_oth
    _, _, _, sig_f, ren_f = dag.eval_policy(pol, s, a_f, compute_renyi=True)
    if dag.w_blk_t is not None and ren_f is not None:
        hv = sig_f[:, dag.w_blk_t].abs()
        dyn_snaps[str(max_steps)] = ((hv < 0.15).float().mean(), ren_f)

    sync_device()
    gpu_ms = 1000.0 * (time.perf_counter() - t0)
    hits = int(ever.sum().item())
    hits_s0 = int(ok_s0.sum().item())
    hits_grad = int((ever & (~ok_s0)).sum().item())
    first_step = -1
    if hits > 0:
        first_step = int(first_step_t[ever].min().item())
        idx0 = int(torch.nonzero(ever, as_tuple=False)[0].item())
        assert verify_cnf(dag.orig_clauses, x_saved[idx0].cpu().numpy()), "CPU VERIFY FAILED!"
    dyn = {}
    for k_st, (lt_t, ren) in dyn_snaps.items():
        dyn[k_st] = dict(blk_lt015=float(lt_t.item()), C_p=ren[0], H2=ren[1], H2_norm=ren[2])
    return dict(
        hit_rate=hits / B, hits_total=hits, hits_s0=hits_s0, hits_grad=hits_grad,
        first_step=first_step, gpu_ms=round(gpu_ms, 1),
        gn_s0=round(float(gn_s0_t.item()), 6), cap_frac=round(float(cap_hits_t.item()) / max_steps, 4),
        dyn=dyn,
    )


# ---------------------------------------------------------------------------
# 5. Gradient Self-Tests (Fail-Fast < 2e-3 on ALL New Modes)
# ---------------------------------------------------------------------------
@torch.no_grad()
def selftest_k4(dag: FastK4BlockDAG):
    s_t = torch.empty((4, dag.d), dtype=torch.float32, device=DEVICE).uniform_(-0.7, 0.7)
    m = float(dag.m_per_blk)
    modes = [
        ("sq_cl", 1.0, 0.0, 0.0),
        ("m_sq_cl", m, 0.0, 0.0),
        ("sq_agg", 0.0, 1.0, 0.0),
        ("sq_agg_div_m", 0.0, 1.0 / m, 0.0),
        ("lin_agg", 0.0, 0.0, 1.0),
        ("lin_agg_div_2k", 0.0, 0.0, 1.0 / 16.0),
        ("interp_0.5", 0.5, 0.5 / m, 0.0),
        ("interp_0.75", 0.25, 0.75 / m, 0.0),
    ]
    for name, c_cl, c_agg, c_lin in modes:
        _, ga, _, _ = dag.eval_mode(s_t, c_cl, c_agg, c_lin)
        gn = torch.zeros_like(ga)
        for j in range(dag.d):
            sp, sm = s_t.clone(), s_t.clone(); sp[:, j] += 1e-3; sm[:, j] -= 1e-3
            Ep, _, _, _ = dag.eval_mode(sp, c_cl, c_agg, c_lin)
            Em, _, _, _ = dag.eval_mode(sm, c_cl, c_agg, c_lin)
            gn[:, j] = -(Ep - Em) / 2e-3
        rel = float((ga - gn).abs().max()) / max(1.0, float(ga.abs().max()))
        assert rel < 2e-3, f"K4 grad self-test FAILED on {name}: {rel}"
        emit("SELFTEST_K4", mode=name, grad_rel=round(rel, 7))


@torch.no_grad()
def selftest_epfl(label: str, dag: FastEPFLMechanismsDAG):
    s_t = torch.empty((4, dag.d), dtype=torch.float32, device=DEVICE).uniform_(-0.7, 0.7)
    a_t = torch.empty((4, dag.oth_pack["m"]), dtype=torch.float32, device=DEVICE).uniform_(0.5, 2.0) if dag.oth_pack["m"] > 0 else torch.ones((4, 0), device=DEVICE)
    for pol in ("sq_cl", "m_sq_cl", "sq_agg", "sq_agg_div_m", "lin_agg", "lin_agg_div_2k", "sq_agg_div_m_noert"):
        _, _, ga, _, _ = dag.eval_policy(pol, s_t, a_t)
        gn = torch.zeros_like(ga)
        for j in range(dag.d):
            sp, sm = s_t.clone(), s_t.clone(); sp[:, j] += 1e-3; sm[:, j] -= 1e-3
            Ep, _, _, _, _ = dag.eval_policy(pol, sp, a_t)
            Em, _, _, _, _ = dag.eval_policy(pol, sm, a_t)
            gn[:, j] = -(Ep - Em) / 2e-3
        rel = float((ga - gn).abs().max()) / max(1.0, float(ga.abs().max()))
        assert rel < 2e-3, f"EPFL grad self-test FAILED on {label} {pol}: {rel}"
        emit("SELFTEST_EPFL", label=label, policy=pol, grad_rel=round(rel, 7))


# ---------------------------------------------------------------------------
# 6. Main Execution
# ---------------------------------------------------------------------------
EPFL_SUBSET = [
    dict(name="epfl_square_sz_o0_12",  rel_path="best_results/size/square_size_2026.blif",      out_indices=list(range(0, 12)), fix_in=0, pred="POS"),
    dict(name="epfl_mult_dp_o0_6",     rel_path="best_results/depth/multiplier_depth_2026.blif",out_indices=list(range(0, 6)),  fix_in=0, pred="POS"),
    dict(name="epfl_adder_dp_o0_12",   rel_path="best_results/depth/adder_depth_2026.blif",     out_indices=list(range(0, 12)), fix_in=0, pred="POS"),
    dict(name="epfl_int2float_dp_all", rel_path="best_results/depth/int2float_depth_2026.blif", out_indices=None,               fix_in=0, pred="POS"),
    dict(name="epfl_cavlc_sz_o5_11",   rel_path="best_results/size/cavlc_size_2026.blif",       out_indices=list(range(5, 11)), fix_in=0, pred="NEG"),
    dict(name="epfl_i2c_sz_o80_92",    rel_path="best_results/size/i2c_size_2026.blif",         out_indices=list(range(80, 92)),fix_in=0, pred="NEG"),
]
SEEDS_5 = [100, 101, 102, 103, 104]
SEEDS_3 = [100, 101, 102]
ALPHAS  = [0.0, 0.15, 0.25, 0.50, 0.65, 0.75, 0.85, 0.95, 1.0]


def main():
    t_all = time.perf_counter()
    torch.manual_seed(2026)

    orbits = compute_b4_orbits_4_10()
    named = _build_named_k4_preds(orbits)
    emit("ENV", gpu=GPU_NAME, device=str(DEVICE), torch=torch.__version__, cuda=str(torch.version.cuda),
         batch=BATCH, steps=STEPS, n_b4_orbits=len(orbits))

    # Pre-build the 5 shared 2-layer base DAGs ONCE!
    bases = {sd: generate_k4_circuit_base(sd) for sd in SEEDS_5}
    k4_dags = {sd: FastK4BlockDAG(bases[sd]) for sd in SEEDS_5}

    # Global one-time warmup + gradient self-test on k=4 kernel
    oc0, rc0, bc0, wA0, wB0 = instantiate_k4_blocks(bases[100], named["Pred-Min"])
    k4_dags[100].load_blocks(oc0, rc0, bc0, wA0, wB0)
    selftest_k4(k4_dags[100])
    # Warmup batch=4096 once
    _ = run_k4_gpu(k4_dags[100], 1.0, 0.0, 0.0, B=BATCH, max_steps=6, seed=0, track_dyn=False)
    sync_device()

    results = dict(
        env=dict(gpu=GPU_NAME, device=str(DEVICE), torch=torch.__version__, cuda=str(torch.version.cuda), batch=BATCH, steps=STEPS),
        part1a_synth_scale=[],
        part1b_epfl_scale_noert=[],
        part2_interp_alpha=[],
        part3_b4_50orbits=[],
    )

    # =========================================================================
    # PART 1A: Synthetic Scale Ablation (M1, globally fixed weights)
    # =========================================================================
    t1a = time.perf_counter()
    for variant in ("Pred-Min", "Pred-Saddle", "Pred-Grad", "Mixed"):
        pA = named["Pred-Min"] if variant == "Mixed" else named[variant]
        pB = named["Pred-Saddle"] if variant == "Mixed" else named[variant]
        for idx, sd in enumerate(SEEDS_5):
            dag = k4_dags[sd]
            oc, rc, bc, wA, wB = instantiate_k4_blocks(bases[sd], pA, pB)
            dag.load_blocks(oc, rc, bc, wA, wB)
            m = float(dag.m_per_blk)  # 10.0

            # Measure empirical init RMS gradient ratio ||grad E_sq_agg|| / ||grad E_sq_cl|| for gnorm control
            gen_g = torch.Generator(device="cpu"); gen_g.manual_seed(42 + idx)
            s0_g = torch.empty((BATCH, dag.d), dtype=torch.float32).uniform_(-0.85, 0.85, generator=gen_g).to(DEVICE)
            _, g_cl, _, _ = dag.eval_mode(s0_g, 1.0, 0.0, 0.0)
            _, g_ag, _, _ = dag.eval_mode(s0_g, 0.0, 1.0, 0.0)
            gn_ratio = float(torch.sqrt((g_ag * g_ag).mean()).item() / max(1e-12, torch.sqrt((g_cl * g_cl).mean()).item()))

            modes_1a = [
                ("sq_cl",            1.0,      0.0,     0.0),
                ("m_sq_cl",          m,        0.0,     0.0),
                ("sq_cl_gnorm",      gn_ratio, 0.0,     0.0),
                ("sq_agg",           0.0,      1.0,     0.0),
                ("sq_agg_div_m",     0.0,      1.0 / m, 0.0),
                ("lin_agg",          0.0,      0.0,     1.0),
                ("lin_agg_div_2k",   0.0,      0.0,     1.0 / 16.0),
                ("lin_agg_m_div_2k", 0.0,      0.0,     m / 16.0),
            ]
            for mname, c_cl, c_agg, c_lin in modes_1a:
                r = run_k4_gpu(dag, c_cl, c_agg, c_lin, B=BATCH, max_steps=STEPS, seed=42 + idx, track_dyn=True)
                row = dict(variant=variant, instance=idx, seed=sd, mode=mname, gn_ratio=round(gn_ratio, 4), **r)
                results["part1a_synth_scale"].append(row)
                emit("PART1A", variant=variant, inst=idx, mode=mname, hit_rate=round(r["hit_rate"], 6),
                     hits=r["hits_total"], gn_s0=r["gn_s0"], cap_frac=r["cap_frac"],
                     H2n_fin=round(r["dyn"]["120"]["H2_norm"], 4), wA_fin=round(r["dyn"]["120"]["wA_lt015"], 4))
    emit("STAGE_DONE", stage="part1a", sec=round(time.perf_counter() - t1a, 2))

    # =========================================================================
    # PART 2: Continuous Spectral Interpolation E_alpha (Section 3.4)
    # Gradient-norm-matched scaling c(alpha) = gn(0)/gn(alpha) preserves exact
    # level sets and critical threshold alpha* = 2 - m/lmin(G_F) while removing
    # step-size starvation as alpha -> 1.
    # =========================================================================
    t2 = time.perf_counter()
    for variant, a_star in (("StrictMin-Weak", 0.191), ("Pred-Min", 0.750), ("XOR4", 1.000), ("Pred-Saddle", None)):
        pred = named[variant]
        for idx, sd in enumerate(SEEDS_5):
            dag = k4_dags[sd]
            oc, rc, bc, wA, wB = instantiate_k4_blocks(bases[sd], pred)
            dag.load_blocks(oc, rc, bc, wA, wB)
            m = float(dag.m_per_blk)
            gen_g = torch.Generator(device="cpu"); gen_g.manual_seed(42 + idx)
            s0_g = torch.empty((BATCH, dag.d), dtype=torch.float32).uniform_(-0.85, 0.85, generator=gen_g).to(DEVICE)
            _, g0, _, _ = dag.eval_mode(s0_g, 1.0, 0.0, 0.0)
            gn_base = float(torch.sqrt((g0 * g0).mean()).item())
            for alpha in ALPHAS:
                _, ga, _, _ = dag.eval_mode(s0_g, 1.0 - alpha, alpha / m, 0.0)
                gn_a = float(torch.sqrt((ga * ga).mean()).item())
                scale_a = gn_base / max(1e-12, gn_a)
                r = run_k4_gpu(dag, scale_a * (1.0 - alpha), scale_a * (alpha / m), 0.0, B=BATCH, max_steps=STEPS, seed=42 + idx, track_dyn=True)
                row = dict(variant=variant, alpha_star=a_star, instance=idx, seed=sd, alpha=alpha, scale_a=round(scale_a, 4), **r)
                results["part2_interp_alpha"].append(row)
            emit("PART2_INST", variant=variant, inst=idx,
                 hits_by_a=[row["hits_total"] for row in results["part2_interp_alpha"][-len(ALPHAS):]])
    emit("STAGE_DONE", stage="part2", sec=round(time.perf_counter() - t2, 2))

    # =========================================================================
    # PART 3: 100% Exhaustive B_4-Orbit Sweep of ALL 8,008 (k=4, |F|=10) Predicates
    # =========================================================================
    t3 = time.perf_counter()
    for orb in orbits:
        oid = orb["orbit_id"]
        pred = (orb["S_vecs"], orb["F_vecs"])
        for idx, sd in enumerate(SEEDS_3):
            dag = k4_dags[sd]
            oc, rc, bc, wA, wB = instantiate_k4_blocks(bases[sd], pred)
            dag.load_blocks(oc, rc, bc, wA, wB)
            gen_g = torch.Generator(device="cpu"); gen_g.manual_seed(42 + idx)
            s0_g = torch.empty((BATCH, dag.d), dtype=torch.float32).uniform_(-0.85, 0.85, generator=gen_g).to(DEVICE)
            _, g_cl, _, _ = dag.eval_mode(s0_g, 1.0, 0.0, 0.0)
            _, g_ag, _, _ = dag.eval_mode(s0_g, 0.0, 1.0, 0.0)
            gn_ratio = float(torch.sqrt((g_ag * g_ag).mean()).item() / max(1e-12, torch.sqrt((g_cl * g_cl).mean()).item()))
            for mname, c_cl, c_agg, c_lin in (
                ("sq_cl",       1.0,      0.0, 0.0),
                ("sq_cl_gnorm", gn_ratio, 0.0, 0.0),
                ("m_sq_cl",     10.0,     0.0, 0.0),
                ("sq_agg",      0.0,      1.0, 0.0),
                ("lin_agg",     0.0,      0.0, 1.0),
            ):
                r = run_k4_gpu(dag, c_cl, c_agg, c_lin, B=BATCH, max_steps=STEPS, seed=42 + idx, track_dyn=False)
                row = dict(
                    orbit_id=oid, cls=orb["cls"], orbit_size=orb["orbit_size"],
                    s_norm=orb["s_norm"], margin=orb["margin"], alpha_star=orb["alpha_star"],
                    instance=idx, seed=sd, mode=mname, gn_ratio=round(gn_ratio, 4),
                    hit_rate=r["hit_rate"], hits_total=r["hits_total"],
                    hits_s0=r["hits_s0"], hits_grad=r["hits_grad"],
                    first_step=r["first_step"], gpu_ms=r["gpu_ms"],
                    gn_s0=r["gn_s0"], cap_frac=r["cap_frac"],
                )
                results["part3_b4_50orbits"].append(row)
        if oid % 10 == 9 or oid == 49:
            emit("PART3_PROG", done_orbits=oid + 1, total_orbits=50, elapsed_sec=round(time.perf_counter() - t3, 1))
    emit("STAGE_DONE", stage="part3", sec=round(time.perf_counter() - t3, 2))

    # =========================================================================
    # PART 1B: Real EPFL Heterogeneous Scale Ablation (M1) + Global ERT-off (M7)
    # =========================================================================
    t1b = time.perf_counter()
    if not os.path.exists(EPFL_REPO):
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/lsils/benchmarks.git", EPFL_REPO])

    epfl_policies = (
        "sq_cl", "m_sq_cl", "sq_agg", "sq_agg_div_m", "lin_agg", "lin_agg_div_2k",
        "sq_cl_noert", "m_sq_cl_noert", "sq_agg_noert", "sq_agg_div_m_noert",
    )
    did_epfl_st = False
    for sp in EPFL_SUBSET:
        path = os.path.join(EPFL_REPO, sp["rel_path"])
        blif_sha = sha256_file(path)
        inputs, outputs, gates = parse_blif_safe(path)
        sel_out = outputs if sp["out_indices"] is None else [outputs[i] for i in sp["out_indices"]]
        sel_in, sel_out, sub_gates = extract_subcone(inputs, outputs, gates, sel_out)
        n_in = len(sel_in)

        for idx, sd in enumerate(SEEDS_5):
            rng = np.random.default_rng(sd)
            lo, hi = int(round(0.40 * n_in)), int(round(0.60 * n_in))
            while True:
                ib = rng.integers(0, 2, size=n_in)
                if lo <= int(ib.sum()) <= hi or n_in < 4: break
            in_dict = {nm: int(ib[j]) for j, nm in enumerate(sel_in)}
            sim = simulate_blif(sel_in, sel_out, sub_gates, in_dict)
            out_dict = {o: sim[o] for o in sel_out}
            nv, clauses, var_of = blif_cone_to_cnf(sel_in, sel_out, sub_gates, out_dict, max_lut_k=6)
            if sp["fix_in"] > 0:
                for nm in sel_in[:sp["fix_in"]]:
                    v = var_of[nm]; clauses.append([v] if in_dict[nm] == 1 else [-v])

            ok, lv, fv, cm, rem, geo = compile_geo_elim_v2(nv, clauses, K_lin=K_LIN_V2, tau_J=-2.5)
            assert ok
            canon_blks = extract_all_canonical_blocks(rem, max_k=7)
            dag_e = FastEPFLMechanismsDAG(nv, clauses, lv, fv, cm, rem, canon_blks)

            if not did_epfl_st:
                selftest_epfl(sp["name"], dag_e)
                did_epfl_st = True

            # Deduplicate *_noert when m_oth == 0 (algebraically identical!)
            cache_e = {}
            for pol in epfl_policies:
                mode, _, use_ert = dag_e.parse_policy(pol)
                eff_ert = use_ert and (dag_e.oth_pack["m"] > 0)
                base_p = pol[:-6] if pol.endswith("_noert") else pol
                key = (base_p, eff_ert)
                if key in cache_e:
                    r = cache_e[key]; dedup = True
                else:
                    r = run_epfl_policy_gpu(dag_e, pol, B=BATCH, max_steps=STEPS, seed=42 + idx)
                    cache_e[key] = r; dedup = False
                row = dict(
                    circuit=sp["name"], pred=sp["pred"], blif_sha=blif_sha,
                    instance=idx, seed=sd, d_free=dag_e.d,
                    n_blks=len(canon_blks), m_oth=dag_e.oth_pack["m"],
                    policy=pol, dedup=dedup, **r,
                )
                results["part1b_epfl_scale_noert"].append(row)
            emit("PART1B_INST", circuit=sp["name"], inst=idx, m_oth=dag_e.oth_pack["m"],
                 hits={p: cache_e[(p[:-6] if p.endswith("_noert") else p, (not p.endswith("_noert")) and dag_e.oth_pack["m"] > 0)]["hits_total"] for p in ("sq_cl", "m_sq_cl", "sq_agg", "sq_agg_div_m", "lin_agg_div_2k", "sq_cl_noert", "sq_agg_noert", "sq_agg_div_m_noert")})
            del dag_e
    emit("STAGE_DONE", stage="part1b", sec=round(time.perf_counter() - t1b, 2))

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, separators=(",", ":"))
    emit("SESSION_C_COMPLETE", total_sec=round(time.perf_counter() - t_all, 1), out_json=OUT_JSON)


if __name__ == "__main__":
    main()
