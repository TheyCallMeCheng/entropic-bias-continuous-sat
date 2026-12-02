#!/usr/bin/env python3
"""
COLAB T4 SESSION G — Causal Placebo / Matched-Random Control for Spectral-Adaptive alpha_b on voter_sz_all.

Tests whether Proposition 4's spectral selection (447 blocks with alpha_b* > 0.90) outperforms
random block selections of the EXACT SAME count and EXACT SAME alpha_b multiset on voter_sz_all
(d_free ~ 2,143, 1,142 blocks, 66,928 clauses, T = 1,000, B = 4,096):

  Policies (3 planted instances x 2 optimizers NormGD 0.20 & Adam 0.10):
    1. reg_090                 : baseline (0 blocks modified, all alpha_b = 0.90)
    2. spectral                : exact Proposition 4 blocks (alpha_b = max(0.90, alpha_b*))
    3. random_unmatched (x3)   : K random blocks out of all 1,142, exact same alpha_b multiset
    4. random_matched_pool (x3): K random blocks stratified by exact (k_b, m_b) across all 1,142 blocks
    5. random_matched_disj (x3): K blocks strictly DISJOINT from spectral (0% overlap), matched (k_b, m_b)
    6. sq_agg                  : all 1,142 blocks set to alpha_b = 1.00
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/tmp"
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import colab_session_c_mechanisms as sc
import colab_session_f_fix_and_adaptive as sf2

DEVICE = sc.DEVICE
GPU_NAME = sc.GPU_NAME
BATCH = 4096
ALPHA0 = 0.90
EPFL_REPO = sc.EPFL_REPO
OUT_JSON = os.environ.get("EXP8_OUT_JSON", "/tmp/risultati_exp8_voter_placebo.json")

print(f"BOOT_SESSION_G | Device: {DEVICE} ({GPU_NAME}) | OUT: {OUT_JSON}", flush=True)


def emit(event, **values):
    print(event, json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


def save_ckpt(results: dict, tag: str):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, separators=(",", ":"))
    os.replace(tmp, OUT_JSON)
    emit("CKPT_SAVED", tag=tag, path=OUT_JSON, bytes=os.path.getsize(OUT_JSON))


def make_placebo_alpha_vectors(dag: sf2.FastTritonAdaptDAG, rand_seed: int):
    """
    Constructs three placebo alpha_b vectors matching the exact count K and multiset of
    spectral alpha_b > 0.90 values:
      - unmatched: uniform random K blocks from [0..n_blk-1]
      - matched_pool: stratified by exact (k_b, m_b) from [0..n_blk-1]
      - matched_disjoint: strictly outside the spectral set (0% overlap), closest (k_b, m_b) match
    """
    rng = np.random.default_rng(rand_seed)
    a_spec = dag.alpha_adapt_t.cpu().numpy().copy()
    k_arr = dag.blk_k_t.cpu().numpy()
    m_arr = dag.blk_m_t.cpu().numpy()
    n_blk = dag.n_blk

    sel_idx = np.where(a_spec > ALPHA0 + 1e-6)[0]
    unsel_idx = np.where(a_spec <= ALPHA0 + 1e-6)[0]
    K = len(sel_idx)
    sel_vals = a_spec[sel_idx].copy()

    # 1. Unmatched random (uniform over all n_blk)
    a_unm = np.full(n_blk, ALPHA0, dtype=np.float32)
    pick_u = rng.choice(n_blk, size=K, replace=False)
    a_unm[pick_u] = rng.permutation(sel_vals)
    ov_unm = int(len(set(pick_u.tolist()) & set(sel_idx.tolist())))

    # 2. Matched random from full pool (exact (k_b, m_b) strata)
    a_mp = np.full(n_blk, ALPHA0, dtype=np.float32)
    by_km_all = defaultdict(list)
    for bi in range(n_blk):
        by_km_all[(int(k_arr[bi]), int(m_arr[bi]))].append(bi)
    by_km_sel = defaultdict(list)
    for bi in sel_idx:
        by_km_sel[(int(k_arr[bi]), int(m_arr[bi]))].append(float(a_spec[bi]))
    pick_mp = []
    for km, vals in by_km_sel.items():
        pool = np.array(by_km_all[km], dtype=np.int64)
        chosen = rng.choice(pool, size=len(vals), replace=False)
        a_mp[chosen] = rng.permutation(vals)
        pick_mp.extend(chosen.tolist())
    ov_mp = int(len(set(pick_mp) & set(sel_idx.tolist())))

    # 3. Matched disjoint random (strictly 0% overlap with spectral set!)
    a_md = np.full(n_blk, ALPHA0, dtype=np.float32)
    by_km_unsel = defaultdict(list)
    for bi in unsel_idx:
        by_km_unsel[(int(k_arr[bi]), int(m_arr[bi]))].append(bi)
    used_disj = set()
    leftover_vals = []
    for km, vals in sorted(by_km_sel.items()):
        pool = np.array(by_km_unsel.get(km, []), dtype=np.int64)
        take = min(len(vals), len(pool))
        vperm = rng.permutation(vals)
        if take > 0:
            chosen = rng.choice(pool, size=take, replace=False)
            a_md[chosen] = vperm[:take]
            used_disj.update(chosen.tolist())
        if take < len(vals):
            leftover_vals.extend(vperm[take:].tolist())
    if leftover_vals:
        # Fill remaining from largest unselected (k, m) blocks (preferring (7, 64))
        rem_pool = [bi for bi in unsel_idx if bi not in used_disj]
        rem_pool.sort(key=lambda bi: (-int(k_arr[bi]), -int(m_arr[bi]), rng.random()))
        chosen_rem = rem_pool[:len(leftover_vals)]
        for bi, val in zip(chosen_rem, rng.permutation(leftover_vals)):
            a_md[bi] = val
            used_disj.add(bi)
    ov_md = int(len(used_disj & set(sel_idx.tolist())))
    assert ov_md == 0, f"Disjoint control overlap nonzero: {ov_md}"
    assert int((a_md > ALPHA0 + 1e-6).sum()) == K
    assert int((a_mp > ALPHA0 + 1e-6).sum()) == K
    assert int((a_unm > ALPHA0 + 1e-6).sum()) == K

    return (
        (a_unm, ov_unm),
        (a_mp, ov_mp),
        (a_md, ov_md),
    )


def main():
    t_all = time.perf_counter()
    torch.manual_seed(2026)
    np.random.seed(2026)
    if not os.path.exists(EPFL_REPO):
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/lsils/benchmarks.git", EPFL_REPO], check=True)

    spec = dict(name="voter_sz_all", family="voter", rel_path="best_results/size/voter_size_2026.blif", out_indices=None)
    results = dict(
        env=dict(gpu=GPU_NAME, device=str(DEVICE), torch=torch.__version__, batch=BATCH, horizon=1000),
        rows=[],
    )
    emit("ENV_G", **results["env"])

    RAND_SEEDS = (1000, 2000, 3000)
    for idx, sd_seed in enumerate((100, 101, 102)):
        t_i = time.perf_counter()
        dag = sf2.build_epfl_adapt(spec, sd_seed)
        a_spec_orig = dag.alpha_adapt_t.clone()

        # Precompute placebo alpha vectors for this instance
        placebos = []
        for r_idx, r_sd in enumerate(RAND_SEEDS):
            (a_unm, ov_u), (a_mp, ov_mp), (a_md, ov_md) = make_placebo_alpha_vectors(dag, r_sd + idx)
            placebos.append((r_idx, r_sd, "random_unmatched", a_unm, ov_u))
            placebos.append((r_idx, r_sd, "random_matched_pool", a_mp, ov_mp))
            placebos.append((r_idx, r_sd, "random_matched_disj", a_md, ov_md))

        for opt_name, lr_v in (("normgd", 0.20), ("adam", 0.10)):
            # 1. Core baselines & spectral
            dag.alpha_adapt_t.copy_(a_spec_orig)
            for pol_label, pol_arg in (("reg_090", "reg_090"), ("spectral", "reg_adapt"), ("sq_agg", "sq_agg")):
                snaps, gms = sf2.run_exact_check_solver(
                    dag, pol_arg, opt_name, lr_v, 1000, record_at=(1000,), check_every=20, seed=42 + idx
                )
                n_mod = 0 if pol_label == "reg_090" else (dag.n_blk if pol_label == "sq_agg" else dag.n_astar_gt090)
                ov = 0 if pol_label == "reg_090" else dag.n_astar_gt090
                results["rows"].append(dict(
                    circuit=spec["name"], instance=idx, seed=sd_seed,
                    d_free=dag.d, n_blks=dag.n_blk, n_smin=dag.n_smin, n_astar_gt090=dag.n_astar_gt090,
                    optimizer=opt_name, lr=lr_v, control=pol_label, rand_idx=-1, n_modified=n_mod, overlap_spectral=ov,
                    run_gpu_ms=gms, **snaps[1000],
                ))

            # 2. Placebo random controls (exact same K and alpha multiset!)
            for r_idx, r_sd, cname, a_vec, ov in placebos:
                dag.alpha_adapt_t.copy_(torch.tensor(a_vec, dtype=torch.float32, device=DEVICE))
                snaps, gms = sf2.run_exact_check_solver(
                    dag, "reg_adapt", opt_name, lr_v, 1000, record_at=(1000,), check_every=20, seed=42 + idx
                )
                results["rows"].append(dict(
                    circuit=spec["name"], instance=idx, seed=sd_seed,
                    d_free=dag.d, n_blks=dag.n_blk, n_smin=dag.n_smin, n_astar_gt090=dag.n_astar_gt090,
                    optimizer=opt_name, lr=lr_v, control=cname, rand_idx=r_idx,
                    n_modified=dag.n_astar_gt090, overlap_spectral=ov,
                    run_gpu_ms=gms, **snaps[1000],
                ))

        emit("VOTER_INST_DONE", instance=idx, seed=sd_seed, n_astar_gt090=dag.n_astar_gt090, sec=round(time.perf_counter() - t_i, 2))
        save_ckpt(results, f"voter_inst_{idx}")

    save_ckpt(results, "session_g_final")
    emit("SESSION_G_COMPLETE", total_sec=round(time.perf_counter() - t_all, 2), out_json=OUT_JSON)


if __name__ == "__main__":
    main()
