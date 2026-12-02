#!/usr/bin/env python3
"""
Comprehensive Analysis of Session D (V3 Peer-Review Experiments: M5, M2, M1, M6).
Reads results/risultati_exp5_v3.json and prints clean Markdown tables ready for paper & peer review.
"""
from __future__ import annotations
import json
import os
import sys
from collections import defaultdict
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SCRIPT_DIR, "results", "risultati_exp5_v3.json")

with open(JSON_PATH) as f:
    D = json.load(f)

print("=" * 84)
print("SESSION D (V3) RESULTS ANALYSIS")
print(f"ENV: {D.get('env')}")
print("=" * 84)


def fmt_pct(x):
    return f"{100.0 * x:.2f}%"


# ---------------------------------------------------------------------------
# PART D1a: Out-of-sample alpha=0.90 on ALL 55 EPFL instances
# ---------------------------------------------------------------------------
d1a = D.get("d1a_epfl55_alpha090", [])
if d1a:
    print("\n### 1. PART D1a — Out-of-Sample alpha=0.90 on ALL 55 EPFL Instances (M5)")
    by_pol = defaultdict(list)
    by_cfg_pol = defaultdict(list)
    for r in d1a:
        by_pol[r["policy"]].append(r)
        by_cfg_pol[(r["circuit"], r["policy"])].append(r)
    pols = ["sq_cl", "sq_agg", "lin_agg", "reg_090", "reg_090_gnorm"]
    cfgs = list(dict.fromkeys(r["circuit"] for r in d1a))
    print(f"{'Circuit':<25} | " + " | ".join(f"{p:>15}" for p in pols))
    print("-" * 115)
    for c in cfgs:
        cells = []
        for p in pols:
            rs = by_cfg_pol[(c, p)]
            m = np.mean([r["hit_rate"] for r in rs])
            s = sum(1 for r in rs if r["hits_total"] > 0)
            cells.append(f"{100*m:6.2f}% ({s}/{len(rs)})")
        print(f"{c:<25} | " + " | ".join(f"{x:>15}" for x in cells))
    print("-" * 115)
    # Overall 55 and 45 non-AIG
    for label, filt in (("ALL 55 EPFL", lambda r: True), ("45 LUT-6 (non-AIG)", lambda r: r["n_blks"] > 0)):
        cells = []
        for p in pols:
            rs = [r for r in by_pol[p] if filt(r)]
            m = np.mean([r["hit_rate"] for r in rs])
            s = sum(1 for r in rs if r["hits_total"] > 0)
            cells.append(f"{100*m:6.2f}% ({s}/{len(rs)})")
        print(f"{label:<25} | " + " | ".join(f"{x:>15}" for x in cells))

    # Paired head-to-head: reg_090 vs sq_agg, reg_090_gnorm vs sq_agg on 45 LUT-6 instances
    for cand in ("reg_090", "reg_090_gnorm"):
        m_agg = {(r["circuit"], r["instance"]): r["hits_total"] for r in by_pol["sq_agg"] if r["n_blks"] > 0}
        m_cnd = {(r["circuit"], r["instance"]): r["hits_total"] for r in by_pol[cand] if r["n_blks"] > 0}
        m_cl  = {(r["circuit"], r["instance"]): r["hits_total"] for r in by_pol["sq_cl"] if r["n_blks"] > 0}
        keys = sorted(m_agg.keys())
        w = sum(1 for k in keys if m_cnd[k] > m_agg[k])
        t = sum(1 for k in keys if m_cnd[k] == m_agg[k])
        l = sum(1 for k in keys if m_cnd[k] < m_agg[k])
        deltas = [(m_cnd[k] - m_agg[k]) / 4096.0 * 100.0 for k in keys]
        w_cl = sum(1 for k in keys if m_cnd[k] > m_cl[k])
        print(f"  Paired {cand} vs sq_agg (45 LUT-6): {w}W / {t}T / {l}L | mean Δ = {np.mean(deltas):+.2f} pp | median Δ = {np.median(deltas):+.2f} pp | vs sq_cl: {w_cl}/45 wins")


# ---------------------------------------------------------------------------
# PART D1b: Out-of-sample alpha=0.90 on ALL 50 B_4 Orbits (150 circuits)
# ---------------------------------------------------------------------------
d1b = D.get("d1b_b4_50orbits_alpha090", [])
if d1b:
    print("\n### 2. PART D1b — Out-of-Sample alpha=0.90 on ALL 50 B_4 Orbits (150 circuits, 100% of 8,008 preds)")
    modes = ["sq_cl", "sq_agg", "lin_agg", "reg_090", "reg_090_gnorm"]
    orb_ids = sorted({r["orbit_id"] for r in d1b})
    orb_meta = {r["orbit_id"]: (r["cls"], r["orbit_size"]) for r in d1b}
    by_om = defaultdict(list)
    for r in d1b:
        by_om[(r["orbit_id"], r["mode"])].append(r)

    # Unweighted (50 orbits) and weighted (8,008 predicates) + per class
    classes = ["strict_min", "saddle", "non_stat_pos", "non_stat_indef"]
    print(f"{'Class / Weighting':<24} | " + " | ".join(f"{m:>16}" for m in modes))
    print("-" * 116)
    for cls in classes:
        oids = [o for o in orb_ids if orb_meta[o][0] == cls]
        cells = []
        for m in modes:
            rs = [r for o in oids for r in by_om[(o, m)]]
            mu = np.mean([r["hit_rate"] for r in rs])
            sol = sum(1 for r in rs if r["hits_total"] > 0)
            cells.append(f"{100*mu:6.2f}% ({sol}/{len(rs)})")
        print(f"{cls:<24} | " + " | ".join(f"{x:>16}" for x in cells))
    print("-" * 116)
    # Unweighted all 50
    cells_u, cells_w = [], []
    tot_w = sum(orb_meta[o][1] for o in orb_ids)
    for m in modes:
        rs = [r for o in orb_ids for r in by_om[(o, m)]]
        mu_u = np.mean([r["hit_rate"] for r in rs])
        sol = sum(1 for r in rs if r["hits_total"] > 0)
        mu_w = sum(orb_meta[o][1] * np.mean([r["hit_rate"] for r in by_om[(o, m)]]) for o in orb_ids) / tot_w
        cells_u.append(f"{100*mu_u:6.2f}% ({sol}/{len(rs)})")
        cells_w.append(f"{100*mu_w:6.2f}% (8,008)")
    print(f"{'All 50 (unweighted)':<24} | " + " | ".join(f"{x:>16}" for x in cells_u))
    print(f"{'All 8,008 (weighted)':<24} | " + " | ".join(f"{x:>16}" for x in cells_w))

    for cand in ("reg_090", "reg_090_gnorm"):
        w = sum(1 for o in orb_ids if np.mean([r["hit_rate"] for r in by_om[(o, cand)]]) > np.mean([r["hit_rate"] for r in by_om[(o, "sq_agg")]]))
        t = sum(1 for o in orb_ids if np.mean([r["hit_rate"] for r in by_om[(o, cand)]]) == np.mean([r["hit_rate"] for r in by_om[(o, "sq_agg")]]))
        l = 50 - w - t
        print(f"  Orbit wins {cand} vs sq_agg (50 orbits): {w}W / {t}T / {l}L")


# ---------------------------------------------------------------------------
# PART D2a: Per-Step Normalized GD Sweep (M2)
# ---------------------------------------------------------------------------
for title, key, group_field, pol_field in (
    ("3. PART D2a (Synth, exact Exp 2 seeds 700..704) — Per-Step Normalized GD", "d2a_synth_normgd", "variant", "mode"),
    ("4. PART D2a (EPFL 30 LUT-6 instances, noERT) — Per-Step Normalized GD", "d2a_epfl30_normgd", "circuit", "policy"),
):
    rows = D.get(key, [])
    if not rows:
        continue
    print(f"\n### {title}")
    etas = sorted({r["eta"] for r in rows})
    pols = list(dict.fromkeys(r[pol_field] for r in rows))
    by_ep = defaultdict(list)
    for r in rows:
        by_ep[(r["eta"], r[pol_field])].append(r)
    print(f"{'eta':<8} | " + " | ".join(f"{p:>18}" for p in pols))
    print("-" * (12 + 21 * len(pols)))
    for eta in etas:
        cells = []
        for p in pols:
            rs = by_ep[(eta, p)]
            mu = np.mean([r["hit_rate"] for r in rs])
            sol = sum(1 for r in rs if r["hits_total"] > 0)
            cells.append(f"{100*mu:6.2f}% ({sol}/{len(rs)})")
        print(f"{eta:<8.2f} | " + " | ".join(f"{x:>18}" for x in cells))
    # Also breakdown at best eta (0.20) per group
    best_eta = 0.20
    grps = list(dict.fromkeys(r[group_field] for r in rows))
    print(f"  Breakdown by {group_field} at eta={best_eta}:")
    for g in grps:
        cells = []
        for p in pols:
            rs = [r for r in rows if r["eta"] == best_eta and r[group_field] == g and r[pol_field] == p]
            mu = np.mean([r["hit_rate"] for r in rs])
            sol = sum(1 for r in rs if r["hits_total"] > 0)
            cells.append(f"{100*mu:6.2f}% ({sol}/{len(rs)})")
        print(f"    {g:<24} | " + " | ".join(f"{x:>18}" for x in cells))
    # Best-of-sweep per policy (oracle LR per policy!)
    print("  Best-LR (oracle over all 5 etas) per policy:")
    for p in pols:
        best_e, best_m, best_s, n_tot = max(
            ((e, np.mean([r["hit_rate"] for r in by_ep[(e, p)]]), sum(1 for r in by_ep[(e, p)] if r["hits_total"] > 0), len(by_ep[(e, p)])) for e in etas),
            key=lambda x: x[1],
        )
        print(f"    {p:<18}: best eta={best_e:.2f} -> {100*best_m:6.2f}% ({best_s}/{n_tot})")


# ---------------------------------------------------------------------------
# PART D2b: Unnormalized Heun LR Sweep (M2)
# ---------------------------------------------------------------------------
for title, key, pol_field in (
    ("5. PART D2b (Synth, exact Exp 2 seeds 700..704) — Unnormalized Heun LR Sweep", "d2b_synth_heun_lr", "mode"),
    ("6. PART D2b (EPFL 30 LUT-6 instances, noERT) — Unnormalized Heun LR Sweep", "d2b_epfl30_heun_lr", "policy"),
):
    rows = D.get(key, [])
    if not rows:
        continue
    print(f"\n### {title}")
    dts = sorted({r["dt_max"] for r in rows})
    pols = list(dict.fromkeys(r[pol_field] for r in rows))
    by_dp = defaultdict(list)
    for r in rows:
        by_dp[(r["dt_max"], r[pol_field])].append(r)
    print(f"{'dt_max':<8} | " + " | ".join(f"{p:>18}" for p in pols))
    print("-" * (12 + 21 * len(pols)))
    for dt_v in dts:
        cells = []
        for p in pols:
            rs = by_dp[(dt_v, p)]
            mu = np.mean([r["hit_rate"] for r in rs])
            sol = sum(1 for r in rs if r["hits_total"] > 0)
            cells.append(f"{100*mu:6.2f}% ({sol}/{len(rs)})")
        print(f"{dt_v:<8.2f} | " + " | ".join(f"{x:>18}" for x in cells))
    # For EPFL, also print 5 hard LUT-6 (excluding i2c)
    if key == "d2b_epfl30_heun_lr":
        print("  EPFL 5 Hard LUT-6 ONLY (25 instances, excluding i2c):")
        for dt_v in dts:
            cells = []
            for p in pols:
                rs = [r for r in by_dp[(dt_v, p)] if r["circuit"] != "epfl_i2c_sz_o80_92"]
                mu = np.mean([r["hit_rate"] for r in rs])
                sol = sum(1 for r in rs if r["hits_total"] > 0)
                cells.append(f"{100*mu:6.2f}% ({sol}/{len(rs)})")
            print(f"    dt={dt_v:<5.2f} | " + " | ".join(f"{x:>18}" for x in cells))


# ---------------------------------------------------------------------------
# PART D3: Reverse-Causality-Free Rényi-2 Entropy Audit (M1 + M6)
# ---------------------------------------------------------------------------
for title, key, pol_field in (
    ("7. PART D3a (Synth, exact Exp 2 seeds 700..704) — Stratified Rényi-2 Audit & Exp 2 Bridge", "d3a_synth_audit", "mode"),
    ("8. PART D3b (EPFL 30 LUT-6 instances, noERT) — Stratified Rényi-2 Audit", "d3b_epfl30_audit", "policy"),
):
    rows = D.get(key, [])
    if not rows:
        continue
    print(f"\n### {title}")
    integs = list(dict.fromkeys(r["integrator"] for r in rows))
    for integ in integs:
        sub = [r for r in rows if r["integrator"] == integ]
        pols = list(dict.fromkeys(r[pol_field] for r in sub))
        print(f"\n  Integrator: {integ}")
        print(f"  {'Policy':<18} | {'Hit% (sol)':>14} | {'ALL H2(0->120) [act6]':>24} | {'UNSOLVED H2(0->120) [act6]':>28} | {'UNSOL H2(tau=1e-3) [act3]':>26} | {'UNSOL eqblk':>11}")
        print("  " + "-" * 134)
        for p in pols:
            prs = [r for r in sub if r[pol_field] == p]
            mu_hit = np.mean([r["hit_rate"] for r in prs])
            sol = sum(1 for r in prs if r["hits_total"] > 0)
            def _agg_step(st_str, grp, fld):
                vals = [r["audit"]["steps"][st_str][grp][fld] for r in prs if r.get("audit") and r["audit"]["steps"].get(st_str, {}).get(grp) and r["audit"]["steps"][st_str][grp].get(fld) is not None]
                return float(np.mean(vals)) if vals else float("nan")
            a0 = _agg_step("0", "all", "H2_tau1e6")
            af = _agg_step("120", "all", "H2_tau1e6")
            aa = _agg_step("120", "all", "frac_act6")
            u0 = _agg_step("0", "unsolved", "H2_tau1e6")
            uf = _agg_step("120", "unsolved", "H2_tau1e6")
            ua = _agg_step("120", "unsolved", "frac_act6")
            u3 = _agg_step("120", "unsolved", "H2_tau1e3")
            ua3 = _agg_step("120", "unsolved", "frac_act3")
            ueq = _agg_step("120", "unsolved", "H2_eqblk_tau1e6")
            print(f"  {p:<18} | {100*mu_hit:6.2f}% ({sol:2d}/{len(prs):2d}) | {a0:.3f} -> {af:.3f} [{100*aa:5.1f}%] | {u0:.3f} -> {uf:.3f} [{100*ua:5.1f}%]     | {u3:.3f} [{100*ua3:5.1f}%]             | {ueq:.3f}")
        # Also print full 7-step UNSOLVED trajectory for each policy
        print("  UNSOLVED H2(tau=1e-6) trajectory at steps [0, 20, 40, 60, 80, 100, 120]:")
        for p in pols:
            prs = [r for r in sub if r[pol_field] == p]
            seq = []
            for st in ("0", "20", "40", "60", "80", "100", "120"):
                vals = [r["audit"]["steps"][st]["unsolved"]["H2_tau1e6"] for r in prs if r.get("audit") and r["audit"]["steps"].get(st, {}).get("unsolved") and r["audit"]["steps"][st]["unsolved"].get("H2_tau1e6") is not None]
                seq.append(f"{np.mean(vals):.3f}" if vals else "  nan")
            print(f"    {p:<18}: " + " -> ".join(seq))

    # For synth heun, print exact Exp 2 bridge by variant
    if key == "d3a_synth_audit":
        print("\n  Exact Exp 2 Bridge (Heun dt=0.12, seeds 700..704):")
        sub = [r for r in rows if r["integrator"] == "heun"]
        for var in ("Pred-Min", "Pred-Saddle", "Pred-Grad", "Mixed"):
            cells = []
            for m in ("sq_cl", "m_sq_cl", "sq_cl_gnorm", "sq_agg", "lin_agg", "reg_090"):
                prs = [r for r in sub if r["variant"] == var and r["mode"] == m]
                mu = np.mean([r["hit_rate"] for r in prs])
                sol = sum(1 for r in prs if r["hits_total"] > 0)
                cells.append(f"{m}:{100*mu:.2f}%({sol}/5)")
            print(f"    {var:<12}: " + " | ".join(cells))
