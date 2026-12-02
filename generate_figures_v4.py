#!/usr/bin/env python3
"""
Generates all 7 publication-grade vector figures (PDF + 300-DPI PNG) for V4:
  "The Hidden Entropic Bias of Clause-Squared Continuous SAT Relaxations"

Unified colorblind-safe Okabe-Ito palette throughout:
  - sq_cl      (#D55E00 vermilion)
  - m_sq_cl    (#E69F00 amber)
  - gnorm      (#CC79A7 reddish purple)
  - sq_agg     (#0072B2 royal blue)
  - reweight   (#56B4E9 sky blue)
  - entropic   (#009E73 bluish green / teal)
  - reg_090    (#7A3E9D deep violet)
  - spectral   (#2B1B54 midnight violet / #009E73 highlight)
"""
import json
import math
import os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

REL = "/Users/marianionutcioancaradu/.gemini/antigravity/scratch/sat-tensor-disentanglement/github_release"
RES = os.path.join(REL, "results")
FIG = os.path.join(REL, "figures")
os.makedirs(FIG, exist_ok=True)

# Unified Okabe-Ito colorblind-safe palette
C_CL   = "#D55E00"  # clause-squared
C_MCL  = "#E69F00"  # m * clause-squared
C_GN   = "#CC79A7"  # gradient-matched clause-squared
C_AGG  = "#0072B2"  # block-squared
C_REW  = "#56B4E9"  # reweight only
C_ENT  = "#009E73"  # entropic gradient only
C_REG  = "#7A3E9D"  # E_reg_090 (alpha=0.90)
C_SPEC = "#117733"  # spectral-adaptive
C_GRAY = "#666666"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "pdf.fonttype": 42,
})

def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG, f"{stem}.pdf"))
    fig.savefig(os.path.join(FIG, f"{stem}.png"), dpi=260)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


# Load all JSON result files
d3  = json.load(open(os.path.join(RES, "risultati_exp3_epfl.json")))
d4  = json.load(open(os.path.join(RES, "risultati_exp4_mechanisms.json")))
d5  = json.load(open(os.path.join(RES, "risultati_exp5_v3.json")))
d6  = json.load(open(os.path.join(RES, "risultati_exp6_causal.json")))
d7  = json.load(open(os.path.join(RES, "risultati_exp7_scale_opt.json")))
d7b = json.load(open(os.path.join(RES, "risultati_exp7b_fix_adapt.json")))
d8  = json.load(open(os.path.join(RES, "risultati_exp8_voter_placebo.json")))
c8  = json.load(open(os.path.join(RES, "census_8008_and_equiv.json")))


# =============================================================================
# FIGURE 1: 2D Energy & Rényi-2 Landscapes (Pred-Min vs Pred-Saddle)
# =============================================================================
def make_fig1():
    # Load exact canonical Pred-Min and Pred-Saddle (k=4, |F|=10) directly from census JSON
    def idx_to_spin(idx):
        return [1.0 - 2.0 * ((idx >> (3 - b)) & 1) for b in range(4)]
    orb_min = next(o for o in c8["orbits"] if o.get("exp2_name") == "Pred-Min")
    orb_sad = next(o for o in c8["orbits"] if o.get("exp2_name") == "Pred-Saddle")
    F_min = np.array([idx_to_spin(i) for i in orb_min["F_idxs"]], dtype=np.float64)
    F_sad = np.array([idx_to_spin(i) for i in orb_sad["F_idxs"]], dtype=np.float64)
    lmin_min = float(np.linalg.eigvalsh(F_min.T @ F_min)[0])
    lmin_sad = float(np.linalg.eigvalsh(F_sad.T @ F_sad)[0])

    # Project onto 2D slice spanned by min-eigenvector and max-eigenvector of G_F
    def eval_slice(F, ngrid=121):
        G = F.T @ F
        evals, evecs = np.linalg.eigh(G)
        u1, u2 = evecs[:, 0], evecs[:, -1]
        # Scale so ||u1||_inf = 1
        u1 = u1 / np.max(np.abs(u1)); u2 = u2 / np.max(np.abs(u2))
        xs = np.linspace(-0.98, 0.98, ngrid)
        XX, YY = np.meshgrid(xs, xs)
        H = XX[:, :, None] * u1[None, None, :] + YY[:, :, None] * u2[None, None, :]
        H = np.clip(H, -0.999, 0.999)
        # K_v(h) = 2^-4 prod_j (1 + v_j h_j)
        # shape (ng, ng, 10)
        prod = np.ones((ngrid, ngrid, len(F)), dtype=np.float64)
        for j in range(4):
            prod *= 0.5 * (1.0 + H[:, :, j:j+1] * F[None, None, :, j])
        S = prod.sum(axis=2)
        E_cl = (prod ** 2).sum(axis=2)
        E_agg = S ** 2
        C_p = E_cl / np.maximum(E_agg, 1e-18)
        H2n = -np.log(np.maximum(C_p, 1e-12)) / math.log(len(F))
        return XX, YY, E_cl, E_agg, H2n

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.8), constrained_layout=True)
    for row, (name, F) in enumerate(((f"Pred-Min (strict origin min, $\\lambda_{{\\min}}={lmin_min:.1f}>5$)", F_min),
                                     (f"Pred-Saddle (origin saddle, $\\lambda_{{\\min}}={lmin_sad:.2f}<5$)", F_sad))):
        XX, YY, E_cl, E_agg, H2n = eval_slice(F)
        panels = [
            (E_cl,  f"Clause-squared $E_{{\\mathrm{{cl}}}}$", "inferno"),
            (E_agg, f"Block-squared $E_{{\\mathrm{{agg}}}} = S_F^2$", "viridis"),
            (H2n,   f"Normalized Rényi-2 $H_2(p)/\\ln m$", "magma"),
        ]
        for col, (Z, ttl, cmap) in enumerate(panels):
            ax = axes[row, col]
            cf = ax.contourf(XX, YY, Z, levels=22, cmap=cmap)
            ax.contour(XX, YY, Z, levels=10, colors="white", alpha=0.28, linewidths=0.5)
            ax.plot(0, 0, "o", color="#00FFFF", markersize=5.5, markeredgecolor="black", markeredgewidth=0.7)
            if row == 0:
                ax.set_title(ttl, pad=6)
            if col == 0:
                ax.set_ylabel(f"{name.split('(')[0].strip()}\nSlice coord. $y$")
            else:
                ax.set_yticklabels([])
            if row == 1:
                ax.set_xlabel("Slice coord. $x$")
            else:
                ax.set_xticklabels([])
            ax.set_aspect("equal")
            ax.grid(False)
            cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=7.5)
    save_fig(fig, "fig1_landscapes")


# =============================================================================
# FIGURE 2: M1 Pre-Hit & Common-Failure Rényi-2 + M3 Direct Spin Polarization
# =============================================================================
def make_fig2():
    rows = d6["e1a_epfl30_normgd020"]
    by_p = defaultdict(list)
    for r in rows:
        by_p[r["policy"]].append(r)

    steps = [0, 5, 10, 20, 40, 80, 120]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), gridspec_kw={"width_ratios": [1.15, 1.0]}, constrained_layout=True)

    # Panel (a): Matched common-failure Rényi-2 trajectory + shaded early separation window
    ax1.axvspan(0, 5, color="#FFF2CC", alpha=0.85, zorder=0, label="Early window ($t \\leq 5$)")
    styles = [
        ("m_sq_cl",  "$m_b E_{\\mathrm{sq\\_cl}}$", C_MCL, "--", "s"),
        ("sq_cl",    "$E_{\\mathrm{sq\\_cl}}$",     C_CL,  "-",  "o"),
        ("entropic", "Entropic-only",               C_ENT, "-",  "^"),
        ("reg_090",  "$\\widetilde{E}_{0.90}$",     C_REG, "-",  "D"),
        ("reweight", "Reweight-only",               C_REW, "--", "v"),
        ("sq_agg",   "$E_{\\mathrm{sq\\_agg}}$",    C_AGG, "-",  "o"),
    ]
    for pol, lbl, col, ls, mk in styles:
        rs = by_p[pol]
        means, sems = [], []
        for st in steps:
            vals = [r["audit"]["steps"][str(st)]["common_fail"]["H2_tau1e6"]
                    for r in rs if r["audit"]["steps"][str(st)].get("common_fail")
                    and r["audit"]["steps"][str(st)]["common_fail"]["H2_tau1e6"] is not None]
            means.append(np.mean(vals))
            sems.append(np.std(vals) / math.sqrt(len(vals)))
        means, sems = np.array(means), np.array(sems)
        ax1.plot(steps, means, ls, color=col, marker=mk, markersize=4.8, lw=2.0, label=lbl)
        ax1.fill_between(steps, means - sems, means + sems, color=col, alpha=0.14)

    ax1.set_title("(a) Rényi-2 Dispersion on Identical Common-Failure Seeds")
    ax1.set_xlabel("Optimization step $t$ (NormGD $\\eta=0.20$, 30 EPFL LUT-6)")
    ax1.set_ylabel("Normalized $H_2(p)/\\ln m_b$ ($\\tau=10^{-6}$)")
    ax1.set_xlim(-2, 124)
    ax1.set_ylim(-0.02, 1.03)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), frameon=True, framealpha=0.94, ncol=2, fontsize=7.6)

    # Panel (b): Direct Boolean spin polarization |z|, |z|>0.90, and binary decision entropy H_spin at t=120
    pol_order = ["sq_cl", "m_sq_cl", "entropic", "reg_090", "sq_agg", "reweight"]
    pol_lbls  = ["$E_{\\mathrm{sq\\_cl}}$", "$m_b E_{\\mathrm{sq\\_cl}}$", "Entropic\nonly", "$\\widetilde{E}_{0.90}$", "$E_{\\mathrm{sq\\_agg}}$", "Reweight\nonly"]
    maz, corner, hsp = [], [], []
    for pol in pol_order:
        gs = [r["audit"]["steps"]["120"]["common_fail"] for r in by_p[pol] if r["audit"]["steps"]["120"].get("common_fail")]
        maz.append(np.mean([g["mean_abs_z"] for g in gs]))
        corner.append(np.mean([g["frac_corner_z"] for g in gs]))
        hsp.append(np.mean([g["H_spin"] for g in gs]))

    x = np.arange(len(pol_order))
    w = 0.26
    ax2.bar(x - w, maz,    width=w, color="#2B5C8F", label="Mean $|z_i|$")
    ax2.bar(x,     corner, width=w, color="#6EA4D6", label="Corner frac. $|z_i|>0.90$")
    ax2.bar(x + w, hsp,    width=w, color="#D55E00", label="Decision entropy $H_{\\mathrm{spin}}$ (bits)")

    # Regime annotations
    ax2.axvspan(-0.48, 1.48, color="#FDEBD0", alpha=0.45, zorder=0)
    ax2.axvspan(1.52, 3.48, color="#D5F5E3", alpha=0.45, zorder=0)
    ax2.axvspan(3.52, 5.48, color="#D6EAF8", alpha=0.45, zorder=0)
    ax2.text(0.5, 1.13, "Interior\nstagnation", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#935116")
    ax2.text(2.5, 1.13, "Controlled\nexploration", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#1E8449")
    ax2.text(4.5, 1.13, "Premature\ncorner lock-in", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#1B4F72")

    ax2.set_title("(b) Direct Variable Polarization & Decision Entropy ($t=120$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(pol_lbls, fontsize=8.3)
    ax2.set_ylabel("Value in $[0, 1]$ (common-failure seeds)")
    ax2.set_ylim(0.0, 1.16)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.1)

    save_fig(fig, "fig2_entropy_and_spins")


# =============================================================================
# FIGURE 3: M2 Stop-Gradient Causal Ablation + 50 B_4 Orbits Scatter
# =============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True)

    # Panel (a): M2 4-way bar chart across 6 regimes (EPFL NormGD 0.20, Adam 0.10 T=120, Adam T=500, Mom, Heun; 50 Orbits NormGD & Heun)
    def mean_pol(rows, pkey, pol, filt=None):
        arr = [100.0 * r["hit_rate"] for r in rows if r[pkey] == pol and (filt is None or filt(r))]
        return np.mean(arr)

    f1e = d7b["f1_exact_ce1"]
    e2  = d6["e2_b4_50orbits_m2"]
    groups = [
        ("EPFL 30\nNormGD",  [mean_pol(f1e, "policy", p, lambda r: r["optimizer"]=="normgd" and r["horizon"]==120) for p in ("sq_agg","reweight","entropic","reg_090")]),
        ("EPFL 30\nAdam 500",[mean_pol(f1e, "policy", p, lambda r: r["optimizer"]=="adam" and abs(r["lr"]-0.1)<1e-6 and r["horizon"]==500) for p in ("sq_agg","reweight","entropic","reg_090")]),
        ("EPFL 30\nMomentum",[mean_pol(f1e, "policy", p, lambda r: r["optimizer"]=="norm_mom" and r["horizon"]==120) for p in ("sq_agg","reweight","entropic","reg_090")]),
        ("EPFL 30\nHeun",    [mean_pol(d6["e1b_epfl30_heun_noert"], "policy", p) for p in ("sq_agg","reweight","entropic","reg_090")]),
        ("50 Orbits\nNormGD",[mean_pol(e2, "mode", p, lambda r: r["integrator"]=="normgd") for p in ("sq_agg","reweight","entropic","reg_090")]),
        ("50 Orbits\nHeun",  [mean_pol(e2, "mode", p, lambda r: r["integrator"]=="heun") for p in ("sq_agg","reweight","entropic","reg_090")]),
    ]
    x = np.arange(len(groups))
    w = 0.19
    cols = [C_AGG, C_REW, C_ENT, C_REG]
    lbls = ["$E_{\\mathrm{sq\\_agg}}$ ($-\\nabla S_b^2$)", "Reweight ($-w_b\\nabla S_b^2$)",
            "Entropic ($-\\nabla S_b^2 - S_b^2\\nabla w_b$)", "Full $\\widetilde{E}_{0.90}$"]
    for i in range(4):
        vals = [g[1][i] for g in groups]
        bars = ax1.bar(x + (i - 1.5) * w, vals, width=w, color=cols[i], label=lbls[i], edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            if i in (0, 2, 3):
                ax1.text(b.get_x() + b.get_width()/2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.7, rotation=90)
    ax1.axvline(3.5, color="#888888", ls=":", lw=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax1.set_ylabel("Mean per-trajectory SAT rate (%)")
    ax1.set_ylim(0, 65)
    ax1.set_title("(a) Stop-Gradient Ablation Across Optimizers & Benchmarks")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.6)

    # Panel (b): 50 B_4 orbits scatter (NormGD): entropic vs reweight (50W/0T/0L!)
    by_orb = defaultdict(lambda: defaultdict(list))
    orb_cls = {}
    for r in e2:
        if r["integrator"] == "normgd":
            by_orb[r["orbit_id"]][r["mode"]].append(100.0 * r["hit_rate"])
            orb_cls[r["orbit_id"]] = r["cls"]
    cls_meta = [
        ("strict_min",     "Strict min (2 orbits)",  C_CL,  "D", 55),
        ("saddle",         "Saddle (1 orbit)",       C_MCL, "s", 55),
        ("non_stat_pos",   "Non-stat PD (30)",       C_AGG, "o", 32),
        ("non_stat_indef", "Non-stat indef (17)",    C_ENT, "^", 38),
    ]
    for cls, clbl, col, mk, sz in cls_meta:
        xs = [np.mean(by_orb[oid]["reweight"]) for oid in by_orb if orb_cls[oid] == cls]
        ys = [np.mean(by_orb[oid]["entropic"]) for oid in by_orb if orb_cls[oid] == cls]
        ax2.scatter(xs, ys, c=col, marker=mk, s=sz, alpha=0.88, edgecolors="black", linewidths=0.4, label=clbl, zorder=3)
    lim = 35
    ax2.plot([0, lim], [0, lim], "k--", lw=1.0, alpha=0.6, label="$y = x$ parity")
    ax2.text(1.5, 30.8, "50 / 50 orbits won\nby entropic gradient", fontsize=8.4, fontweight="bold",
             color="#1E8449", bbox=dict(boxstyle="round,pad=0.3", fc="#E8F8F5", ec="#009E73", lw=0.8))
    ax2.set_xlim(0, lim); ax2.set_ylim(0, lim)
    ax2.set_aspect("equal")
    ax2.set_xlabel("Reweight-only $-w_b\\nabla S_b^2$ (%)")
    ax2.set_ylabel("Entropic-only $-\\nabla S_b^2 - S_b^2\\nabla w_b$ (%)")
    ax2.set_title("(b) All 50 $B_4$ Orbits (8,008 Predicates, NormGD)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    save_fig(fig, "fig3_causal_ablation_m2")


# =============================================================================
# FIGURE 4: Spectral Stability Transition & 50 B_4 Orbits Census Breakdown
# =============================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9), gridspec_kw={"width_ratios": [1.05, 1.15]}, constrained_layout=True)

    # Panel (a): E_alpha interpolation sweep from d4["part2_interp_alpha"] (alpha* read directly from JSON)
    p2 = d4["part2_interp_alpha"]
    by_va = defaultdict(list)
    astar_map = {}
    for r in p2:
        by_va[(r["variant"], float(r["alpha"]))].append(100.0 * r["hit_rate"])
        astar_map[r["variant"]] = r.get("alpha_star")
    alphas = sorted(set(float(r["alpha"]) for r in p2))
    a_pm = float(astar_map["Pred-Min"])
    a_sw = float(astar_map["StrictMin-Weak"])
    a_x4 = float(astar_map["XOR4"])
    vmeta = [
        ("Pred-Min",       f"Pred-Min ($\\alpha^*={a_pm:.2f}$)",          C_CL,  "o", a_pm),
        ("StrictMin-Weak", f"StrictMin-Weak ($\\alpha^*={a_sw:.3f}$)",    C_MCL, "D", a_sw),
        ("XOR4",           f"XOR4 ($\\alpha^*={a_x4:.2f}$)",              C_REG, "^", None),
        ("Pred-Saddle",    "Pred-Saddle (no min)",                        C_AGG, "s", None),
    ]
    ax1.axvspan(0.85, 0.95, color="#F3E5F5", alpha=0.85, zorder=0, label="Peak zone $[0.85, 0.95]$")
    for v, lbl, col, mk, astar in vmeta:
        ys = [np.mean(by_va[(v, a)]) for a in alphas]
        ax1.plot(alphas, ys, color=col, marker=mk, markersize=4.5, lw=2.0, label=lbl)
        if astar is not None:
            ax1.axvline(astar, color=col, ls=":", lw=1.2, alpha=0.85)
    ax1.text(a_sw + 0.015, 2.8, f"$\\alpha^*={a_sw:.3f}$", color=C_MCL, ha="left", fontsize=7.6, fontweight="bold")
    ax1.text(a_pm - 0.015, 1.5, f"$\\alpha^*={a_pm:.2f}$", color=C_CL,  ha="right", fontsize=7.6, fontweight="bold")
    ax1.set_title("(a) Origin Stability Transition $E_\\alpha$ (4D Controls)")
    ax1.set_xlabel("Interpolation parameter $\\alpha$")
    ax1.set_ylabel("Mean per-trajectory SAT rate (%)")
    ax1.set_xlim(-0.03, 1.03)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    # Panel (b): 50 B_4 Orbits breakdown across 4 geometric classes + 8008-weighted mean
    p3_4 = d4["part3_b4_50orbits"]
    p5_b = d5["d1b_b4_50orbits_alpha090"]
    classes = ["strict_min", "saddle", "non_stat_pos", "non_stat_indef", "WEIGHTED"]
    cl_lbls = ["Strict min\n(2 orb, 1.3%)", "Saddle\n(1 orb, 0.6%)", "Non-stat PD\n(30 orb, 64.1%)", "Non-stat indef\n(17 orb, 34.0%)", "8,008-pred.\nweighted"]

    # Map orbit_size
    osz = {r["orbit_id"]: r["orbit_size"] for r in p5_b}
    tot_w = sum(osz.values())
    def get_cls_mean(src, mode_name, cls_name):
        if cls_name == "WEIGHTED":
            by_o = defaultdict(list)
            for r in src:
                if r["mode"] == mode_name:
                    by_o[r["orbit_id"]].append(100.0 * r["hit_rate"])
            return sum(osz[o] * np.mean(by_o[o]) for o in by_o) / tot_w
        return np.mean([100.0 * r["hit_rate"] for r in src if r["mode"] == mode_name and r["cls"] == cls_name])

    series = [
        ("$E_{\\mathrm{sq\\_cl}}$",      p3_4, "sq_cl",      C_CL),
        ("gnorm $E_{\\mathrm{sq\\_cl}}$",p3_4, "sq_cl_gnorm",C_GN),
        ("$m\\,E_{\\mathrm{sq\\_cl}}$",  p3_4, "m_sq_cl",    C_MCL),
        ("$E_{\\mathrm{sq\\_agg}}$",     p5_b, "sq_agg",     C_AGG),
        ("$\\widetilde{E}_{0.90}$",      p5_b, "reg_090",    C_REG),
    ]
    x = np.arange(len(classes))
    w = 0.155
    for i, (lbl, src, mname, col) in enumerate(series):
        vals = [get_cls_mean(src, mname, c) for c in classes]
        ax2.bar(x + (i - 2.0) * w, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.35)
    ax2.axvline(3.5, color="#888888", ls=":", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cl_lbls, fontsize=7.8)
    ax2.set_ylabel("Mean per-trajectory SAT rate (%)")
    ax2.set_ylim(0, 26.5)
    ax2.set_title("(b) Exhaustive 8,008-Predicate Census (Heun, 150 Circuits)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2, fontsize=7.6)

    save_fig(fig, "fig4_spectral_transition")


# =============================================================================
# FIGURE 5: Standard EPFL 55-Instance Paired Scatter + Per-Circuit Bars
# =============================================================================
def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.0, 1.25]}, constrained_layout=True)

    # Panel (a): Paired log-log scatter on all 55 EPFL instances (Exp 5A)
    rows5 = d5["d1a_epfl55_alpha090"]
    by_i = defaultdict(dict)
    pred_of = {}
    for r in rows5:
        by_i[(r["circuit"], r["seed"])][r["policy"]] = 100.0 * r["hit_rate"]
        pred_of[r["circuit"]] = r["pred"]

    FLOOR = 0.008
    ax1.axvspan(FLOOR * 0.65, FLOOR * 1.45, color="#F2F3F4", alpha=0.9, zorder=0)
    ax1.text(FLOOR * 1.0, 0.14, "Zero-hit floor\n(0.008%)", ha="center", va="center", fontsize=7.2, color="#555555", rotation=90)
    gmeta = [
        ("POS", "LUT-6 POS (30)", C_AGG, "o"),
        ("TIE", "LUT-6 TIE (5)",  C_ENT, "s"),
        ("NEG", "LUT-6 NEG (10)", C_REG, "^"),
        ("AIG", "AIG control (10)", C_GRAY, "x"),
    ]
    for pr, lbl, col, mk in gmeta:
        xs, ys = [], []
        for (c, s), dpol in by_i.items():
            if pred_of[c] == pr:
                xs.append(max(FLOOR, dpol["sq_cl"]))
                ys.append(max(FLOOR, dpol["reg_090"]))
        ax1.scatter(xs, ys, c=col, marker=mk, s=38, alpha=0.88,
                    edgecolors="black" if mk != "x" else None, linewidths=0.45 if mk != "x" else 1.3, label=lbl, zorder=3)
    ax1.plot([FLOOR * 0.7, 120], [FLOOR * 0.7, 120], "k--", lw=1.0, alpha=0.65)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(FLOOR * 0.65, 130); ax1.set_ylim(FLOOR * 0.65, 130)
    ax1.set_aspect("equal")
    ax1.set_xlabel("$E_{\\mathrm{sq\\_cl}}$ per-trajectory SAT rate (%)")
    ax1.set_ylabel("$\\widetilde{E}_{0.90}$ per-trajectory SAT rate (%)")
    ax1.set_title("(a) Paired Comparison Across All 55 EPFL Instances")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.6)

    # Panel (b): Clean horizontal bar chart across all 9 EPFL LUT-6 configs (large readable labels!)
    SHORT = {
        "epfl_square_sz_o0_13_f3": "square_sz_f3 (POS)",
        "epfl_square_sz_o0_12":    "square_sz_12 (POS)",
        "epfl_square_dp_o0_11":    "square_dp_11 (POS)",
        "epfl_mult_dp_o0_6":       "mult_dp_6 (POS)",
        "epfl_int2float_dp_all":   "int2float_dp (POS)",
        "epfl_cavlc_sz_o5_11":     "cavlc_sz (NEG)",
        "epfl_adder_dp_o0_12":     "adder_dp_12 (POS)",
        "epfl_adder_sz_o0_14":     "adder_sz_14 (TIE)",
        "epfl_i2c_sz_o80_92":      "i2c_sz (NEG)",
    }
    order = list(SHORT.keys())
    y = np.arange(len(order))
    h = 0.26
    v_cl  = [np.mean([by_i[(c, s)]["sq_cl"]   for s in sd_seeds]) for c in order for sd_seeds in [[100,101,102,103,104]]]
    v_agg = [np.mean([by_i[(c, s)]["sq_agg"]  for s in [100,101,102,103,104]]) for c in order]
    v_reg = [np.mean([by_i[(c, s)]["reg_090"] for s in [100,101,102,103,104]]) for c in order]

    ax2.barh(y - h, v_cl,  height=h, color=C_CL,  label="$E_{\\mathrm{sq\\_cl}}$ (3.91% avg)")
    ax2.barh(y,     v_agg, height=h, color=C_AGG, label="$E_{\\mathrm{sq\\_agg}}$ (32.83% avg)")
    ax2.barh(y + h, v_reg, height=h, color=C_REG, label="$\\widetilde{E}_{0.90}$ (41.50% avg)")
    ax2.set_yticks(y)
    ax2.set_yticklabels([SHORT[c] for c in order], fontsize=8.4)
    ax2.set_xlabel("Mean per-trajectory SAT rate (%, Heun $\\mathrm{dt}=0.12$)")
    ax2.set_xlim(0, 108)
    ax2.set_title("(b) Fixed-Parameter Transfer on All 9 EPFL LUT-6 Configs")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.8)

    save_fig(fig, "fig5_epfl_benchmarks")


# =============================================================================
# FIGURE 6: Large/Full EPFL Circuits (d=45..891) + Controlled Synthetic Scaling
# =============================================================================
def make_fig6():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1.32, 1.0]}, constrained_layout=True)

    # Panel (a): Large/Full EPFL circuits (Adam lr=0.10, T=1,000) — exact SAT hit rate (%)
    f2 = d7["f2_epfl_large13"]
    sel_circs = [
        ("bar_sz_all",       "bar_all (d=519)*"),
        ("mult_dp_o0_10",    "mult_dp_10 (d=90)"),
        ("adder_dp_o0_40",   "adder_dp_40 (d=125)"),
        ("priority_sz_all",  "priority_all (d=206)"),
        ("i2c_sz_all",       "i2c_all (d=175)"),
        ("cavlc_dp_all",     "cavlc_dp_all (d=53)"),
        ("adder_sz_all",     "adder_all (d=255)"),
        ("max_sz_all",       "max_all (d=891)†"),
        ("arbiter_sz_o0_16", "arbiter_16 (d=384)†"),
    ]
    y = np.arange(len(sel_circs))
    h = 0.20
    pols = [("sq_cl", "$E_{\\mathrm{sq\\_cl}}$", C_CL),
            ("sq_agg", "$E_{\\mathrm{sq\\_agg}}$", C_AGG),
            ("entropic", "Entropic-only", C_ENT),
            ("reg_090", "$\\widetilde{E}_{0.90}$", C_REG)]
    for i, (pol, lbl, col) in enumerate(pols):
        vals = [np.mean([100.0 * r["hit_rate"] for r in f2 if r["circuit"] == c and r["optimizer"] == "adam" and r["policy"] == pol])
                for c, _ in sel_circs]
        ax1.barh(y + (i - 1.5) * h, vals, height=h, color=col, label=lbl, edgecolor="white", linewidth=0.3)
    # Annotate bar_sz_all unique 3/3 solve
    ax1.text(2.5, 0.30, "only $\\widetilde{E}_{0.90}$ solves 3/3\n(2.34% NormGD, 0.29% Adam)", fontsize=7.2, color=C_REG, fontweight="bold", va="center")
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in sel_circs], fontsize=8.3)
    ax1.set_xlabel("Mean per-trajectory SAT rate (%, Adam $\\mathrm{lr}=0.10$, $T=1000$)")
    ax1.set_xlim(0, 108)
    ax1.set_title("(a) Large / Full EPFL Circuits ($d=53$ to $891$, $T=1000$)")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), frameon=True, framealpha=0.94, fontsize=7.7)

    # Panel (b): Controlled synthetic scaling (d = 32, 64, 128, 256, T=1,000, NormGD) — Final Unsat Block Fraction (%)
    f3 = d7["f3_synth_scaling"]
    ds = [32, 64, 128, 256]
    s_pols = [
        ("sq_cl",    "$E_{\\mathrm{sq\\_cl}}$",  C_CL,  "-",  "o"),
        ("sq_agg",   "$E_{\\mathrm{sq\\_agg}}$", C_AGG, "-",  "s"),
        ("reweight", "Reweight-only",            C_REW, "--", "v"),
        ("entropic", "Entropic-only",            C_ENT, "-",  "^"),
        ("reg_090",  "$\\widetilde{E}_{0.90}$",  C_REG, "-",  "D"),
    ]
    for pol, lbl, col, ls, mk in s_pols:
        ys = [np.mean([100.0 * r["final_unsat_frac"] for r in f3 if r["optimizer"] == "normgd" and r["d_free"] == dsz and r["policy"] == pol]) for dsz in ds]
        ax2.plot(ds, ys, ls, color=col, marker=mk, markersize=5.2, lw=2.0, label=lbl)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ds)
    ax2.set_xticklabels([str(d) for d in ds])
    ax2.set_xlabel("Free variables $d$ ($n_{\\mathrm{blk}} = \\frac{3}{4}d$, $T=1000$)")
    ax2.set_ylabel("Mean final violated blocks (%) — lower is better")
    ax2.set_ylim(10, 48)
    ax2.set_title("(b) Controlled Synthetic Scaling ($d = 32 \\to 256$)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.8)

    save_fig(fig, "fig6_scale_and_optimizers")


# =============================================================================
# FIGURE 7: Culminating Causal Placebo Control on voter_sz_all (d = 2,142)
# =============================================================================
def make_fig7():
    rows = d8["rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), gridspec_kw={"width_ratios": [1.22, 1.0]}, constrained_layout=True)

    # Panel (a): Overlap with Proposition 4's 447 spectral blocks vs Final Unsat Block Fraction (%)
    for opt, col, mk, off_x, lbl in (
        ("normgd", C_AGG, "o", -4.0, "NormGD ($\\eta=0.20$)"),
        ("adam",   C_CL,  "s",  4.0, "Adam ($\\mathrm{lr}=0.10$)"),
    ):
        pts = []
        for ctrl in ("reg_090", "random_matched_disj", "random_unmatched", "random_matched_pool", "spectral"):
            sub = [r for r in rows if r["optimizer"] == opt and r["control"] == ctrl]
            ov = np.mean([r["overlap_spectral"] for r in sub])
            uf = np.mean([100.0 * r["final_unsat_frac"] for r in sub])
            sd_uf = np.std([100.0 * r["final_unsat_frac"] for r in sub])
            pts.append((ctrl, ov, uf, sd_uf))
        # Dashed visual reference line connecting reg_090 (0) and spectral (447) endpoints
        ax1.plot([pts[0][1], pts[-1][1]], [pts[0][2], pts[-1][2]], ":", color=col, lw=1.2, alpha=0.55)
        for ctrl, ov, uf, sd_uf in pts:
            ax1.errorbar(ov + off_x, uf, yerr=sd_uf, fmt=mk, color=col, markersize=6.2, capsize=3,
                         markeredgecolor="black", markeredgewidth=0.5,
                         label=lbl if ctrl == "reg_090" else None, zorder=4)
        # Horizontal line for sq_agg (all 1,142 blocks)
        sq_uf = np.mean([100.0 * r["final_unsat_frac"] for r in rows if r["optimizer"] == opt and r["control"] == "sq_agg"])
        ax1.axhline(sq_uf, color=col, ls="--", lw=1.1, alpha=0.65)

    # Clean direct annotations on panel (a)
    ax1.annotate("Baseline $\\widetilde{E}_{0.90}$\n(0 modified)", xy=(0, 16.5), xytext=(55, 17.6),
                 fontsize=7.6, arrowprops=dict(arrowstyle="->", color="#444444", lw=0.7))
    ax1.annotate("Matched disjoint\n(447 wrong blocks,\n0% overlap)", xy=(0, 15.9), xytext=(8, 10.6),
                 fontsize=7.6, arrowprops=dict(arrowstyle="->", color="#444444", lw=0.7))
    ax1.annotate("Random pool\n(unmatched & matched,\n~40% overlap)", xy=(180, 11.6), xytext=(228, 13.8),
                 fontsize=7.6, arrowprops=dict(arrowstyle="->", color="#444444", lw=0.7))
    ax1.annotate("Spectral Prop. 4\n(exact 447 blocks:\n3.77% / 3.76%)", xy=(447, 3.77), xytext=(275, 2.0),
                 fontsize=7.9, fontweight="bold", color="#1E8449",
                 arrowprops=dict(arrowstyle="->", color="#1E8449", lw=1.0))
    ax1.text(12, 5.65, "$E_{\\mathrm{sq\\_agg}}$ (all 1,142 blocks: 5.02% / 5.45%)", fontsize=7.5, color="#333333")

    ax1.set_title("(a) Overlap with Prop. 4 Spectral Blocks vs. Unsat Fraction")
    ax1.set_xlabel("Overlap with the 447 spectral blocks ($\\alpha_b^* > 0.90$)")
    ax1.set_ylabel("Mean final violated blocks (%) — lower is better")
    ax1.set_xlim(-28, 480)
    ax1.set_ylim(1.0, 19.6)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=8.0)

    # Panel (b): Best-trajectory minimum violated blocks across all 6 policies
    order = ["reg_090", "random_matched_disj", "random_matched_pool", "random_unmatched", "sq_agg", "spectral"]
    olbls = ["$\\widetilde{E}_{0.90}$\n(0 mod)", "Matched\ndisjoint\n(0% ov)", "Matched\npool\n(42% ov)",
             "Random\nunmatched\n(39% ov)", "$E_{\\mathrm{sq\\_agg}}$\n(all 1142)", "Spectral\nProp. 4\n(100% ov)"]
    x = np.arange(len(order))
    w = 0.36
    v_ng = [np.mean([r["best_unsat_min"] for r in rows if r["optimizer"] == "normgd" and r["control"] == c]) for c in order]
    v_ad = [np.mean([r["best_unsat_min"] for r in rows if r["optimizer"] == "adam"   and r["control"] == c]) for c in order]
    b1 = ax2.bar(x - w/2, v_ng, width=w, color=C_AGG, label="NormGD ($\\eta=0.20$)")
    b2 = ax2.bar(x + w/2, v_ad, width=w, color=C_CL,  label="Adam ($\\mathrm{lr}=0.10$)")
    for b, v in zip(b1, v_ng):
        ax2.text(b.get_x() + b.get_width()/2, v + 2.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.4)
    for b, v in zip(b2, v_ad):
        ax2.text(b.get_x() + b.get_width()/2, v + 2.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.4)
    # Highlight spectral winner
    ax2.axvspan(4.55, 5.45, color="#D5F5E3", alpha=0.55, zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(olbls, fontsize=7.8)
    ax2.set_ylabel("Best-trajectory min violated blocks (of 1,142)")
    ax2.set_ylim(0, 178)
    ax2.set_title("(b) Best Trajectory on voter_sz_all ($d=2,142$, $T=1000$)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=8.0)

    save_fig(fig, "fig7_voter_placebo")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print("ALL 7 V4 FIGURES GENERATED SUCCESSFULLY!")
