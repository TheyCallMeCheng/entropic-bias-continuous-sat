#!/usr/bin/env python3
"""Comprehensive analysis of Session E (M1, M2, M3 causal mechanism isolation)."""
import json
from collections import defaultdict
import numpy as np

BASE = "/Users/marianionutcioancaradu/.gemini/antigravity/scratch/sat-tensor-disentanglement/github_release/results"
D = json.load(open(f"{BASE}/risultati_exp6_causal.json"))

def print_m2_epfl(title, rows, policies):
    print(f"\n{'='*78}\n{title}\n{'='*78}")
    by_p = defaultdict(list)
    by_i = defaultdict(dict)
    by_c = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_p[r["policy"]].append(r)
        by_i[(r["circuit"], r["seed"])][r["policy"]] = 100.0 * r["hit_rate"]
        by_c[r["circuit"]][r["policy"]].append(100.0 * r["hit_rate"])

    for p in policies:
        rs = by_p[p]
        hr = np.mean([100.0 * r["hit_rate"] for r in rs])
        sol = sum(1 for r in rs if r["hits_total"] > 0)
        gn = np.mean([r["gn_s0"] for r in rs])
        print(f"  {p:12s}: mean={hr:6.2f}%  solved={sol:2d}/{len(rs)}  gn_s0={gn:.4f}")

    print("\n  Pairwise W/T/L (30 instances):")
    pairs = [
        ("reweight", "sq_agg"), ("entropic", "sq_agg"), ("reg_090", "sq_agg"),
        ("entropic", "reweight"), ("reg_090", "reweight"), ("reg_090", "entropic"),
    ]
    if "reweight_mn" in policies:
        pairs.insert(1, ("reweight_mn", "sq_agg"))
        pairs.insert(4, ("entropic", "reweight_mn"))
    for a, b in pairs:
        if a not in policies or b not in policies:
            continue
        w = sum(1 for k in by_i if by_i[k][a] > by_i[k][b] + 1e-9)
        t = sum(1 for k in by_i if abs(by_i[k][a] - by_i[k][b]) <= 1e-9)
        l = len(by_i) - w - t
        diff = np.mean([by_i[k][a] - by_i[k][b] for k in by_i])
        print(f"    {a:12s} vs {b:12s}: {w:2d}W / {t:2d}T / {l:2d}L  (mean diff = {diff:+6.2f} pp)")

    print("\n  Per-circuit breakdown (%):")
    hdr = f"  {'circuit':24s} " + " ".join(f"{p:>11s}" for p in policies)
    print(hdr)
    for c in sorted(by_c.keys()):
        vals = " ".join(f"{np.mean(by_c[c][p]):10.2f}%" for p in policies)
        print(f"  {c:24s} {vals}")

    # Leave-one-circuit-out for entropic - sq_agg and entropic - reweight
    circs = sorted(by_c.keys())
    print("\n  Leave-One-Circuit-Out (entropic vs sq_agg & reweight):")
    for drop in circs:
        ks = [k for k in by_i if k[0] != drop]
        d_es = np.mean([by_i[k]["entropic"] - by_i[k]["sq_agg"] for k in ks])
        d_er = np.mean([by_i[k]["entropic"] - by_i[k]["reweight"] for k in ks])
        d_rs = np.mean([by_i[k]["reweight"] - by_i[k]["sq_agg"] for k in ks])
        print(f"    drop {drop:22s}: rew-agg={d_rs:+6.2f}pp | ent-agg={d_es:+6.2f}pp | ent-rew={d_er:+6.2f}pp")


def print_m1_m3_epfl(title, rows, policies):
    print(f"\n{'='*78}\n{title} — M1 (Pre-Hit & Common-Fail) + M3 (Spin Polarization & Decision Entropy)\n{'='*78}")
    by_p = defaultdict(list)
    for r in rows:
        by_p[r["policy"]].append(r)

    print("\n  --- M1a: Pre-Hit Unconditional H2_tau1e6 (ALL 4096 trajs) & ever_by_t (%) ---")
    steps = ("0", "5", "10", "20", "40", "80", "120")
    for p in policies:
        rs = by_p[p]
        parts = []
        for st in steps:
            h2 = [r["audit"]["steps"][st]["all"]["H2_tau1e6"] for r in rs if r["audit"]["steps"][st]["all"]["H2_tau1e6"] is not None]
            ev = np.mean([100.0 * r["audit"]["steps"][st]["all"]["ever_by_t"] for r in rs])
            parts.append(f"t={st:>3s}:{np.mean(h2):.3f}({ev:4.1f}%)")
        print(f"  {p:12s}: " + " | ".join(parts))

    print("\n  --- M1b: Common-Failure Intersection (EXACT SAME SEEDS failing all 4 core energies) ---")
    ncfs = [r["audit"]["n_common_fail"] for r in by_p[policies[0]]]
    print(f"  Common-failure seeds per instance: mean={np.mean(ncfs):.1f}, min={min(ncfs)}, max={max(ncfs)}, nonzero_inst={sum(1 for x in ncfs if x>0)}/30")
    for p in policies:
        rs = by_p[p]
        parts = []
        for st in ("0", "5", "10", "20", "40", "80", "120"):
            h2 = [r["audit"]["steps"][st]["common_fail"]["H2_tau1e6"]
                  for r in rs if r["audit"]["steps"][st].get("common_fail") and r["audit"]["steps"][st]["common_fail"]["H2_tau1e6"] is not None]
            parts.append(f"t={st:>3s}:{np.mean(h2):.3f}")
        h2_3 = [r["audit"]["steps"]["120"]["common_fail"]["H2_tau1e3"]
                for r in rs if r["audit"]["steps"]["120"].get("common_fail") and r["audit"]["steps"]["120"]["common_fail"]["H2_tau1e3"] is not None]
        print(f"  {p:12s}: " + " | ".join(parts) + f" || tau1e-3@120:{np.mean(h2_3):.3f}")

    print("\n  --- M3: Spin Polarization, Decision Entropy, Sign Flips, Rounded Unsat (t=120) ---")
    for grp in ("common_fail", "unsolved", "all"):
        print(f"  [{grp}]")
        for p in policies:
            rs = by_p[p]
            gs = [r["audit"]["steps"]["120"][grp] for r in rs if r["audit"]["steps"]["120"].get(grp)]
            maz = np.mean([g["mean_abs_z"] for g in gs])
            fcz = np.mean([100.0 * g["frac_corner_z"] for g in gs])
            hsp = np.mean([g["H_spin"] for g in gs])
            uns = np.mean([100.0 * g["unsat_cl_frac"] for g in gs])
            unc = np.mean([g["unsat_cl_cnt"] for g in gs])
            flp = np.mean([g["flips_cum"] for g in gs])
            wlt = np.mean([100.0 * g["wire_lt015"] for g in gs])
            wb  = np.mean([g["wb_mean6"] for g in gs if g["wb_mean6"] is not None])
            print(f"    {p:12s}: |z|={maz:.3f}, |z|>.9={fcz:5.1f}%, H_spin={hsp:.3f}, wire<.15={wlt:5.1f}%, unsat={uns:5.2f}% ({unc:5.1f} cl), flips={flp:5.2f}, wb={wb:.3f}")


def print_e2_orbits(rows):
    print(f"\n{'='*78}\nSTAGE E2: ALL 50 B_4 Orbits (150 circuits = 8,008 predicates) — M2 Ablation\n{'='*78}")
    for integ, modes in (
        ("heun",   ("sq_agg", "reweight", "reweight_mn", "entropic", "reg_090")),
        ("normgd", ("sq_agg", "reweight", "entropic", "reg_090")),
    ):
        print(f"\n  === Integrator: {integ} ===")
        sub = [r for r in rows if r["integrator"] == integ]
        by_m = defaultdict(list)
        by_orb_m = defaultdict(lambda: defaultdict(list))
        orb_sz = {}
        orb_cls = {}
        for r in sub:
            by_m[r["mode"]].append(r)
            by_orb_m[r["orbit_id"]][r["mode"]].append(100.0 * r["hit_rate"])
            orb_sz[r["orbit_id"]] = r["orbit_size"]
            orb_cls[r["orbit_id"]] = r["cls"]

        tot_w = sum(orb_sz.values())
        for m in modes:
            rs = by_m[m]
            unw = np.mean([100.0 * r["hit_rate"] for r in rs])
            sol = sum(1 for r in rs if r["hits_total"] > 0)
            wtd = sum(orb_sz[oid] * np.mean(by_orb_m[oid][m]) for oid in by_orb_m) / tot_w
            print(f"    {m:12s}: unweighted={unw:6.2f}%  8008-weighted={wtd:6.2f}%  solved={sol:3d}/150")

        # Orbit-level (50 orbits) W/T/L
        print("    Orbit-level W/T/L (50 orbits):")
        pairs = [("reweight","sq_agg"), ("entropic","sq_agg"), ("reg_090","sq_agg"), ("entropic","reweight"), ("reg_090","reweight"), ("reg_090","entropic")]
        if integ == "heun":
            pairs.insert(1, ("reweight_mn","sq_agg"))
            pairs.insert(4, ("entropic","reweight_mn"))
        for a, b in pairs:
            w = sum(1 for oid in by_orb_m if np.mean(by_orb_m[oid][a]) > np.mean(by_orb_m[oid][b]) + 1e-9)
            t = sum(1 for oid in by_orb_m if abs(np.mean(by_orb_m[oid][a]) - np.mean(by_orb_m[oid][b])) <= 1e-9)
            l = 50 - w - t
            print(f"      {a:12s} vs {b:12s}: {w:2d}W / {t:2d}T / {l:2d}L")

        # By geometric class
        print("    By geometric class (unweighted %):")
        hdr = f"      {'class':18s} " + " ".join(f"{m:>11s}" for m in modes)
        print(hdr)
        for cls in ("strict_min", "saddle", "non_stat_pd", "non_stat_indef"):
            vals = []
            for m in modes:
                vs = [100.0 * r["hit_rate"] for r in by_m[m] if r["cls"] == cls]
                vals.append(f"{np.mean(vs):10.2f}%")
            print(f"      {cls:18s} " + " ".join(vals))


print_m2_epfl("STAGE E1a: 30 EPFL LUT-6 — NormGD eta=0.20 (noERT)", D["e1a_epfl30_normgd020"],
              ["sq_cl", "m_sq_cl", "sq_agg", "reweight", "entropic", "reg_090"])
print_m1_m3_epfl("STAGE E1a (NormGD eta=0.20)", D["e1a_epfl30_normgd020"],
                 ["sq_cl", "m_sq_cl", "sq_agg", "reweight", "entropic", "reg_090"])

print_m2_epfl("STAGE E1b: 30 EPFL LUT-6 — Heun dt=0.12 (noERT)", D["e1b_epfl30_heun_noert"],
              ["sq_cl", "m_sq_cl", "sq_agg", "reweight", "reweight_mn", "entropic", "reg_090"])
print_m1_m3_epfl("STAGE E1b (Heun dt=0.12 noERT)", D["e1b_epfl30_heun_noert"],
                 ["sq_cl", "m_sq_cl", "sq_agg", "reweight", "reweight_mn", "entropic", "reg_090"])

print_m2_epfl("STAGE E1c: 30 EPFL LUT-6 — NormGD eta=0.35 (noERT)", D["e1c_epfl30_normgd035"],
              ["sq_agg", "reweight", "entropic", "reg_090"])

print_e2_orbits(D["e2_b4_50orbits_m2"])
