#!/usr/bin/env python3
"""Comprehensive analysis of Session F (F0 Triton speedup, F1 Adam/Momentum/T=500, F2 14 large/full EPFL, F3 synthetic scaling d=32..256)."""
import json
from collections import defaultdict
import numpy as np

BASE = "/Users/marianionutcioancaradu/.gemini/antigravity/scratch/sat-tensor-disentanglement/github_release/results"
D = json.load(open(f"{BASE}/risultati_exp7_scale_opt.json"))
CORE6 = ("sq_cl", "m_sq_cl", "sq_agg", "reweight", "entropic", "reg_090")

print("="*86)
print("PART F0: TRITON SPEEDUP & EXACTNESS")
print("="*86)
print(json.dumps(D["f0_speedup"], indent=2))

print("\n" + "="*86)
print("PART F1: OPTIMIZER & LONG-HORIZON GENERALIZATION (30 Standard EPFL LUT-6, noERT)")
print("="*86)
f1 = D["f1_epfl30_optimizers"]
cfgs = sorted(set((r["optimizer"], r["lr"], r["max_steps"]) for r in f1))
for opt, lr, steps in cfgs:
    sub = [r for r in f1 if r["optimizer"]==opt and r["lr"]==lr and r["max_steps"]==steps]
    print(f"\n  --- {opt} (lr={lr}, T={steps}) ---")
    by_i = defaultdict(dict)
    for r in sub:
        by_i[(r["circuit"], r["seed"])][r["policy"]] = 100.0 * r["hit_rate"]
    for p in CORE6:
        rs = [r for r in sub if r["policy"]==p]
        hr = np.mean([100.0*r["hit_rate"] for r in rs])
        sol = sum(1 for r in rs if r["hits_total"] > 0)
        h2u = [r["H2_unsol"] for r in rs if r["H2_unsol"] is not None]
        hsp = [r["H_spin_unsol"] for r in rs if r["H_spin_unsol"] is not None]
        ms  = np.mean([r["gpu_ms"] for r in rs])
        print(f"    {p:10s}: mean={hr:6.2f}%  solved={sol:2d}/30  H2_unsol={np.mean(h2u) if h2u else np.nan:.3f}  H_spin_u={np.mean(hsp) if hsp else np.nan:.3f}  ms={ms:6.1f}")
    for a, b in (("reweight","sq_agg"), ("entropic","sq_agg"), ("reg_090","sq_agg"), ("entropic","reweight"), ("reg_090","reweight")):
        w = sum(1 for k in by_i if by_i[k][a] > by_i[k][b] + 1e-9)
        t = sum(1 for k in by_i if abs(by_i[k][a] - by_i[k][b]) <= 1e-9)
        l = len(by_i) - w - t
        df = np.mean([by_i[k][a] - by_i[k][b] for k in by_i])
        print(f"      {a:10s} vs {b:10s}: {w:2d}W/{t:2d}T/{l:2d}L ({df:+6.2f}pp)")

print("\n" + "="*86)
print("PART F2: 14 LARGE / FULL EPFL CIRCUITS (12 FAMILIES, d=45..2142, T=1,000, B=4,096)")
print("="*86)
f2 = D["f2_epfl_large13"]
circ_order = []
for r in f2:
    if r["circuit"] not in circ_order:
        circ_order.append(r["circuit"])

for opt in ("normgd", "adam"):
    print(f"\n  === Optimizer: {opt} (T=1,000) — Exact SAT Hit Rate (%) [instances solved / 3] ===")
    hdr = f"  {'circuit':18s} {'d':>4s} {'blk':>4s} {'cl':>6s} | " + " ".join(f"{p:>11s}" for p in CORE6)
    print(hdr)
    print("  " + "-"*(len(hdr)-2))
    tot_sol = defaultdict(int)
    tot_hr = defaultdict(list)
    tot_uns = defaultdict(list)
    tot_h2 = defaultdict(list)
    for c in circ_order:
        sub = [r for r in f2 if r["circuit"]==c and r["optimizer"]==opt]
        d0 = sub[0]["d_free"]; nb0 = sub[0]["n_blks"]; mb0 = sub[0]["m_blk"]
        cells = []
        for p in CORE6:
            rs = [r for r in sub if r["policy"]==p]
            hr = np.mean([100.0*r["hit_rate"] for r in rs])
            sol = sum(1 for r in rs if r["hits_total"] > 0)
            tot_sol[p] += sol
            tot_hr[p].extend([100.0*r["hit_rate"] for r in rs])
            tot_uns[p].extend([100.0*r["final_unsat_frac"] for r in rs])
            for r in rs:
                if r["H2_unsol"] is not None:
                    tot_h2[p].append(r["H2_unsol"])
            cells.append(f"{hr:6.2f}%({sol})")
        print(f"  {c:18s} {d0:4d} {nb0:4d} {mb0:6d} | " + " ".join(f"{x:>11s}" for x in cells))
    print("  " + "-"*(len(hdr)-2))
    print(f"  {'OVERALL (42 inst)':35s} | " + " ".join(f"{np.mean(tot_hr[p]):6.2f}%({tot_sol[p]:2d})" for p in CORE6))
    print(f"  {'MEAN FINAL UNSAT BLK %':35s} | " + " ".join(f"{np.mean(tot_uns[p]):10.2f}%" for p in CORE6))
    print(f"  {'MEAN H2_unsol':35s} | " + " ".join(f"{np.mean(tot_h2[p]):11.3f}" for p in CORE6))

    print(f"\n  === Optimizer: {opt} (T=1,000) — Mean Final Unsat Blocks (%) & Best Min Unsat Blocks ===")
    for c in circ_order:
        sub = [r for r in f2 if r["circuit"]==c and r["optimizer"]==opt]
        cells = []
        for p in CORE6:
            rs = [r for r in sub if r["policy"]==p]
            uf = np.mean([100.0*r["final_unsat_frac"] for r in rs])
            mn = min(r["best_unsat_min"] for r in rs)
            cells.append(f"{uf:5.2f}%[{mn:3d}]")
        print(f"  {c:18s} | " + " ".join(f"{x:>11s}" for x in cells))

print("\n" + "="*86)
print("PART F3: CONTROLLED SYNTHETIC SCALING CURVE (d in {32, 64, 128, 256}, T=1,000)")
print("="*86)
f3 = D["f3_synth_scaling"]
for opt in ("normgd", "adam"):
    print(f"\n  === Optimizer: {opt} (T=1,000) ===")
    for d_sz in (32, 64, 128, 256):
        print(f"\n  [d_free = {d_sz}, n_blks = {(3*d_sz)//4}]")
        for var in ("Pred-Min", "Pred-Saddle", "Pred-Grad", "ALL"):
            sub = [r for r in f3 if r["optimizer"]==opt and r["d_free"]==d_sz and (var=="ALL" or r["variant"]==var)]
            cells = []
            for p in CORE6:
                rs = [r for r in sub if r["policy"]==p]
                hr = np.mean([100.0*r["hit_rate"] for r in rs])
                sol = sum(1 for r in rs if r["hits_total"] > 0)
                uf = np.mean([100.0*r["final_unsat_frac"] for r in rs])
                cells.append(f"{hr:5.2f}%({sol:2d}/{len(rs):2d})[u{uf:4.1f}%]")
            print(f"    {var:11s}: " + " | ".join(cells))
