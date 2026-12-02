#!/usr/bin/env python3
"""
Statistical & summary analysis for Experiments 3 and 4:
  - Circuit-clustered bootstrap 95% CIs and paired Wilcoxon / sign tests (M3)
  - Summary tables for Part 1A (synthetic scale ablation), Part 1B (EPFL scale + global ERT-off + Rényi-2),
    Part 2 (continuous spectral interpolation E_alpha), and Part 3 (exhaustive 50 B_4-orbit sweep).
"""
from __future__ import annotations
import json
import math
import os
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")


def bootstrap_ci(vals, n_boot=10000, seed=42):
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def clustered_bootstrap_ci(groups: dict, n_boot=10000, seed=42):
    """Resamples clusters (e.g. 6 source EPFL circuits) with replacement."""
    keys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picked = rng.integers(0, len(keys), size=len(keys))
        vals = [v for k_i in picked for v in groups[keys[k_i]]]
        boot_means[b] = float(np.mean(vals))
    all_v = [v for k in keys for v in groups[k]]
    return float(np.mean(all_v)), float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def analyze_exp3_stats():
    d3 = json.load(open(os.path.join(RES, "risultati_exp3_epfl.json")))
    rows = [r for r in d3["exp3_rows"] if r["compiler"] == "v2_guarded"]
    by_key = {(r["circuit"], r["instance"], r["policy"]): r for r in rows}
    ctrls = {(c["circuit"], c["instance"]): c for c in d3["exp3_ctrls"]}

    def src_circuit(cname):
        for s in ("adder", "cavlc", "i2c", "int2float", "mult", "square"):
            if s in cname:
                return s
        return cname

    print("=== EXP 3 STATISTICAL SUMMARY (55 instances, 6 source circuits) ===")
    for pol in ("native_sq_cl", "sel_sq_agg", "sel_lin_agg", "all_sq_agg", "all_lin_agg"):
        diffs_all = []
        diffs_app = []
        by_src = defaultdict(list)
        wins = ties = losses = 0
        for (circ, inst), c in sorted(ctrls.items()):
            h_p = 100.0 * by_key[(circ, inst, pol)]["hit_rate"]
            h_0 = 100.0 * by_key[(circ, inst, "native_sq_cl")]["hit_rate"]
            diff = h_p - h_0
            diffs_all.append(diff)
            by_src[src_circuit(circ)].append(diff)
            if c["n_smin"] + c["n_nonmin"] > 0:
                diffs_app.append(diff)
            if h_p > h_0: wins += 1
            elif h_p < h_0: losses += 1
            else: ties += 1
        mu_i, lo_i, hi_i = bootstrap_ci(diffs_all)
        mu_c, lo_c, hi_c = clustered_bootstrap_ci(by_src)
        print(f"  {pol:14s}: W/T/L={wins:2d}/{ties:2d}/{losses:2d} | paired Δ={mu_i:+6.2f}pp (inst 95%CI [{lo_i:+5.2f},{hi_i:+5.2f}], cluster-6 95%CI [{lo_c:+5.2f},{hi_c:+5.2f}])")


def analyze_exp4():
    p4 = os.path.join(RES, "risultati_exp4_mechanisms.json")
    if not os.path.exists(p4):
        print("risultati_exp4_mechanisms.json not found.")
        return
    d4 = json.load(open(p4))

    print("\n=== PART 1A: SYNTHETIC SCALE ABLATION (Exp 2, 20 instances, globally fixed weights) ===")
    modes_1a = ["sq_cl", "m_sq_cl", "sq_cl_gnorm", "sq_agg", "sq_agg_div_m", "lin_agg", "lin_agg_div_2k", "lin_agg_m_div_2k"]
    for var in ("Pred-Min", "Pred-Saddle", "Pred-Grad", "Mixed"):
        print(f"  [{var}]")
        for m in modes_1a:
            rs = [r for r in d4["part1a_synth_scale"] if r["variant"] == var and r["mode"] == m]
            hr = [100.0 * r["hit_rate"] for r in rs]
            sol = sum(1 for r in rs if r["hits_total"] > 0)
            gn = np.mean([r["gn_s0"] for r in rs])
            cap = np.mean([r["cap_frac"] for r in rs])
            h2 = np.mean([r["dyn"]["120"]["H2_norm"] for r in rs])
            wA = 100.0 * np.mean([r["dyn"]["120"]["wA_lt015"] for r in rs])
            print(f"    {m:17s}: mean={np.mean(hr):6.2f}% med={np.median(hr):6.2f}% ({sol}/5) | gn0={gn:.4f} cap={cap:.3f} | H2n={h2:.3f} wA<0.15={wA:5.1f}%")

    print("\n=== PART 1B: EPFL HETEROGENEOUS SCALE ABLATION + GLOBAL ERT-OFF (30 instances, 6 configs) ===")
    pols_1b = ["sq_cl", "m_sq_cl", "sq_agg", "sq_agg_div_m", "lin_agg", "lin_agg_div_2k",
               "sq_cl_noert", "m_sq_cl_noert", "sq_agg_noert", "sq_agg_div_m_noert"]
    for p in pols_1b:
        rs = [r for r in d4["part1b_epfl_scale_noert"] if r["policy"] == p]
        hr = [100.0 * r["hit_rate"] for r in rs]
        sol = sum(1 for r in rs if r["hits_total"] > 0)
        h2 = np.mean([r["dyn"]["120"]["H2_norm"] for r in rs if "120" in r["dyn"]])
        lt = 100.0 * np.mean([r["dyn"]["120"]["blk_lt015"] for r in rs if "120" in r["dyn"]])
        print(f"  {p:19s}: mean={np.mean(hr):6.2f}% med={np.median(hr):6.2f}% ({sol:2d}/30) | H2n={h2:.3f} blk<0.15={lt:5.1f}%")
    print("  Per-circuit breakdown (mean hit% & solved/5):")
    circs = sorted({r["circuit"] for r in d4["part1b_epfl_scale_noert"]})
    for c in circs:
        line = f"    {c:22s}:"
        for p in ("sq_cl", "m_sq_cl", "sq_agg_div_m", "sq_agg", "lin_agg_div_2k", "sq_cl_noert", "sq_agg_noert", "sq_agg_div_m_noert"):
            rs = [r for r in d4["part1b_epfl_scale_noert"] if r["circuit"] == c and r["policy"] == p]
            mu = 100.0 * np.mean([r["hit_rate"] for r in rs])
            sol = sum(1 for r in rs if r["hits_total"] > 0)
            line += f" {p}={mu:5.2f}%({sol})"
        print(line)

    print("\n=== PART 2: CONTINUOUS SPECTRAL INTERPOLATION E_alpha (grad-norm matched) ===")
    alphas = sorted({r["alpha"] for r in d4["part2_interp_alpha"]})
    for var in ("StrictMin-Weak", "Pred-Min", "XOR4", "Pred-Saddle"):
        parts = []
        h2s = []
        for a in alphas:
            rs = [r for r in d4["part2_interp_alpha"] if r["variant"] == var and r["alpha"] == a]
            mu = 100.0 * np.mean([r["hit_rate"] for r in rs])
            sol = sum(1 for r in rs if r["hits_total"] > 0)
            h2 = np.mean([r["dyn"]["120"]["H2_norm"] for r in rs])
            parts.append(f"a={a:.2f}:{mu:5.2f}%({sol})")
            h2s.append(f"{h2:.2f}")
        print(f"  {var:15s}: " + " | ".join(parts))
        print(f"    {'H2_norm':13s}: " + " | ".join(f"a={a:.2f}:{h}" for a, h in zip(alphas, h2s)))

    print("\n=== PART 3: EXHAUSTIVE 50 B_4-ORBIT SWEEP (ALL 8,008 PREDICATES, 3 seeds each) ===")
    by_om = defaultdict(list)
    for r in d4["part3_b4_50orbits"]:
        by_om[(r["orbit_id"], r["mode"])].append(r)
    for cls in ("strict_min", "saddle", "non_stat_pos", "non_stat_indef"):
        oids = sorted({r["orbit_id"] for r in d4["part3_b4_50orbits"] if r["cls"] == cls})
        tot_preds = sum(by_om[(oid, "sq_cl")][0]["orbit_size"] for oid in oids)
        print(f"  [{cls}] ({len(oids)} B_4 orbits, {tot_preds} predicates):")
        for m in ("sq_cl", "sq_cl_gnorm", "m_sq_cl", "sq_agg", "lin_agg"):
            orb_means = [100.0 * np.mean([r["hit_rate"] for r in by_om[(oid, m)]]) for oid in oids]
            w_means = sum(by_om[(oid, m)][0]["orbit_size"] * om for oid, om in zip(oids, orb_means)) / tot_preds
            sol_inst = sum(1 for oid in oids for r in by_om[(oid, m)] if r["hits_total"] > 0)
            print(f"    {m:13s}: orbit-mean={np.mean(orb_means):6.2f}% (med={np.median(orb_means):6.2f}%) | pred-weighted={w_means:6.2f}% | solved={sol_inst}/{3*len(oids)}")
        # Win/tie/loss of sq_agg vs sq_cl_gnorm and sq_cl across orbits in this class
        w_gn = sum(1 for oid in oids if np.mean([r["hit_rate"] for r in by_om[(oid, "sq_agg")]]) > np.mean([r["hit_rate"] for r in by_om[(oid, "sq_cl_gnorm")]]))
        w_cl = sum(1 for oid in oids if np.mean([r["hit_rate"] for r in by_om[(oid, "sq_agg")]]) > np.mean([r["hit_rate"] for r in by_om[(oid, "sq_cl")]]))
        w_m  = sum(1 for oid in oids if np.mean([r["hit_rate"] for r in by_om[(oid, "sq_agg")]]) > np.mean([r["hit_rate"] for r in by_om[(oid, "m_sq_cl")]]))
        print(f"    sq_agg orbit wins: vs sq_cl = {w_cl}/{len(oids)}, vs sq_cl_gnorm = {w_gn}/{len(oids)}, vs m_sq_cl = {w_m}/{len(oids)}")


if __name__ == "__main__":
    analyze_exp3_stats()
    analyze_exp4()
