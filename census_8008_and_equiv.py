#!/usr/bin/env python3
"""
CPU Exhaustive Census & Equivalence Verification:
  1. Exhaustively classifies ALL C(16, 10) = 8,008 canonical 4-input predicates (|F|=10, |S|=6)
     under Proposition 1 AND partitions them into exact hypercube symmetry (B_4, |B_4|=384) orbits.
  2. Verifies exact solution-set equivalence (equisatisfiability + exact solution count parity)
     of frozen GeoElim v2 on small random/circuit CNFs by brute-forcing all 2^n assignments.
  3. Verifies the Rényi-2 concentration identity & E_alpha interpolation Hessian identity numerically.
"""
from __future__ import annotations
import itertools
import json
import os
import time
from collections import Counter, defaultdict
import numpy as np


# 16 vertices of {-1, +1}^4 indexed 0..15 by bitmask (bit j = 0 -> +1, bit j = 1 -> -1)
VERTS = np.array([[1 - 2 * ((i >> j) & 1) for j in range(4)] for i in range(16)], dtype=np.int8)
VERTS_F = VERTS.astype(np.float64)


def build_b4_permutations():
    """All 384 elements of the signed permutation group B_4 acting on {0..15}."""
    perms = []
    for p in itertools.permutations(range(4)):
        for signs in itertools.product((0, 1), repeat=4):
            # vertex mask i -> bit j of new vertex is ((i >> p[j]) & 1) ^ signs[j]
            mapping = [0] * 16
            for i in range(16):
                nv = 0
                for j in range(4):
                    b = ((i >> p[j]) & 1) ^ signs[j]
                    nv |= (b << j)
                mapping[i] = nv
            perms.append(tuple(mapping))
    return perms


def classify_F(idxs):
    F = VERTS_F[list(idxs)]
    m = len(idxs)
    s = F.sum(axis=0)
    G = F.T @ F
    eigs = np.linalg.eigvalsh(G)
    lmin = float(eigs[0])
    lmax = float(eigs[-1])
    snorm = float(np.linalg.norm(s))
    margin = lmin - 0.5 * m
    if snorm < 1e-12:
        if margin > 1e-9:
            cls = "strict_min"
        elif abs(margin) <= 1e-9:
            cls = "boundary_stat"
        else:
            cls = "saddle"
    else:
        if margin > 1e-9:
            cls = "non_stat_pos"
        elif abs(margin) <= 1e-9:
            cls = "non_stat_bound"
        else:
            cls = "non_stat_indef"
    return cls, snorm, lmin, lmax, margin, [round(float(x), 6) for x in eigs]


def census_8008():
    t0 = time.perf_counter()
    b4 = build_b4_permutations()
    assert len(b4) == 384

    # Work on S (size 6) since |S|=6 is faster to canonicalize and 1-to-1 with |F|=10
    orbits = {}  # canon_S_mask -> dict
    class_counts = Counter()
    all_16 = set(range(16))

    # Precompute bit-shift tables for ultra-fast canonicalization
    # Represent a subset of {0..15} as a 16-bit integer!
    # For each g in b4, map mask -> new_mask via 4-bit nibbles? Even simpler:
    # For each 6-subset S, compute min over 384 g of sum(1 << g[v] for v in S).
    b4_bits = [[1 << g[v] for v in range(16)] for g in b4]

    for S in itertools.combinations(range(16), 6):
        s_mask = 0
        for v in S:
            s_mask |= (1 << v)
        # Canonicalize only if not seen yet? Even checking all 8008 with a seen set is instant!
        if s_mask in orbits:
            continue
        # Generate full orbit of s_mask
        orb = set()
        canon = 1 << 17
        for gb in b4_bits:
            nm = gb[S[0]] | gb[S[1]] | gb[S[2]] | gb[S[3]] | gb[S[4]] | gb[S[5]]
            orb.add(nm)
            if nm < canon:
                canon = nm
        F_idxs = tuple(sorted(all_16 - set(S)))
        cls, snorm, lmin, lmax, margin, eigs = classify_F(F_idxs)
        # Check if balanced (each coordinate appears equally? No, just record orbit info)
        info = dict(
            canon_S_mask=canon,
            S_idxs=list(S),
            F_idxs=list(F_idxs),
            orbit_size=len(orb),
            cls=cls,
            s_norm=round(snorm, 6),
            lmin=round(lmin, 6),
            lmax=round(lmax, 6),
            margin=round(margin, 6),
            G_eigs=eigs,
            alpha_star=(round(2.0 - 10.0 / lmin, 6) if (cls == "strict_min") else None),
        )
        for nm in orb:
            orbits[nm] = canon
        class_counts[cls] += len(orb)
        orbits[("REP", canon)] = info

    reps = sorted([v for k, v in orbits.items() if isinstance(k, tuple)], key=lambda r: (r["cls"], -r["margin"], r["s_norm"], r["canon_S_mask"]))
    total_predicates = sum(r["orbit_size"] for r in reps)
    assert total_predicates == 8008, f"Expected 8008, got {total_predicates}"

    # Check where our Exp 2 predicates land!
    # Exp 2 predicates:
    # Pred-Min: Exact-2-of-4 (Hamming weight 2 in {0,1}^4)
    pm_S = sorted([i for i in range(16) if bin(i).count("1") == 2])
    # Pred-Saddle: {++++, ----, ++--, --++, ++-+, --+-} -> bitmasks: 0, 15, 12, 3, 4, 11 (Wait: bit j=0 -> +1, bit j=1 -> -1)
    def vec_to_idx(v):
        m = 0
        for j, s in enumerate(v):
            if s == -1: m |= (1 << j)
        return m
    ps_S = sorted([vec_to_idx(v) for v in [(1,1,1,1),(-1,-1,-1,-1),(1,1,-1,-1),(-1,-1,1,1),(1,1,-1,1),(-1,-1,1,-1)]])
    pg_S = sorted([vec_to_idx(v) for v in [(1,1,1,1),(-1,1,1,1),(1,-1,1,1),(1,1,-1,1),(1,1,1,-1),(1,1,-1,-1)]])

    def mask_of(lst):
        m = 0
        for x in lst: m |= (1 << x)
        return m

    named = {
        "Pred-Min": orbits[mask_of(pm_S)],
        "Pred-Saddle": orbits[mask_of(ps_S)],
        "Pred-Grad": orbits[mask_of(pg_S)],
    }
    for r in reps:
        r["exp2_name"] = next((nm for nm, cm in named.items() if cm == r["canon_S_mask"]), None)

    dt = time.perf_counter() - t0
    print(f"Census of all 8,008 (k=4, |F|=10) predicates completed in {dt:.3f}s")
    print(f"Total distinct B_4 orbits: {len(reps)}")
    orb_by_cls = Counter(r["cls"] for r in reps)
    for cls in sorted(class_counts.keys()):
        print(f"  {cls:16s}: {class_counts[cls]:4d} predicates across {orb_by_cls[cls]:2d} B_4 orbits")
    print("\nDetailed B_4 orbits:")
    for i, r in enumerate(reps):
        tag = f"  <-- {r['exp2_name']}" if r["exp2_name"] else ""
        astar = f"a*={r['alpha_star']:.3f}" if r["alpha_star"] is not None else "       "
        print(f"  [{i:2d}] {r['cls']:14s} orb={r['orbit_size']:3d}  |s|={r['s_norm']:5.2f}  lmin-5={r['margin']:+6.3f}  {astar}  eigs={r['G_eigs']}{tag}")

    return reps, dict(class_counts), dict(orb_by_cls)


def verify_identities():
    """Verify Rényi-2 identity and E_alpha Hessian & gradient identities numerically."""
    rng = np.random.default_rng(12345)
    max_renyi_err = 0.0
    max_loggrad_err = 0.0
    max_ea_grad_err = 0.0
    max_ea_hess_err = 0.0
    eps = 1e-5

    # Test on XOR4, Pred-Min, Pred-Saddle, Pred-Grad
    test_Fs = [
        [i for i in range(16) if bin(i).count("1") % 2 == 1],  # XOR4
        [i for i in range(16) if bin(i).count("1") != 2],      # Pred-Min
        [i for i in range(16) if i not in {0, 15, 12, 3, 4, 11}],  # Pred-Saddle
        [i for i in range(16) if i not in {0, 1, 2, 4, 8, 12}],    # Pred-Grad
    ]
    for F_idxs in test_Fs:
        F = VERTS_F[F_idxs]
        m, k = F.shape
        s_F = F.sum(axis=0)
        G_F = F.T @ F

        def K_vec(h):
            return (2.0 ** (-k)) * np.prod(1.0 + F * h[None, :], axis=1)

        def E_cl(h):
            K = K_vec(h); return float(np.sum(K * K))

        def E_agg(h):
            S = float(np.sum(K_vec(h))); return S * S

        def H2(h):
            K = K_vec(h); S = float(np.sum(K)); p = K / S
            return float(-np.log(np.sum(p * p)))

        # 1. Rényi-2 identity and log-gradient identity at 10 random interior points
        for _ in range(10):
            h = rng.uniform(-0.85, 0.85, size=k)
            K = K_vec(h); S = float(np.sum(K)); p = K / S
            err = abs(E_cl(h) - (S * S) * float(np.sum(p * p)))
            max_renyi_err = max(max_renyi_err, err)

            # FD log-gradient check: grad(log E_cl) = grad(log E_agg) - grad(H2)
            g_lcl = np.zeros(k); g_lagg = np.zeros(k); g_h2 = np.zeros(k)
            for j in range(k):
                e = np.zeros(k); e[j] = eps
                g_lcl[j]  = (np.log(E_cl(h + e))  - np.log(E_cl(h - e)))  / (2 * eps)
                g_lagg[j] = (np.log(E_agg(h + e)) - np.log(E_agg(h - e))) / (2 * eps)
                g_h2[j]   = (H2(h + e)            - H2(h - e))            / (2 * eps)
            max_loggrad_err = max(max_loggrad_err, float(np.max(np.abs(g_lcl - (g_lagg - g_h2)))))

        # 2. E_alpha = (1 - a) E_cl + (a / m) E_agg at h = 0 for a in {0, 0.3, 0.75, 1.0}
        for a in (0.0, 0.3, 0.75, 1.0):
            def Ea(h):
                return (1.0 - a) * E_cl(h) + (a / m) * E_agg(h)
            h0 = np.zeros(k)
            g_fd = np.zeros(k); H_fd = np.zeros((k, k))
            for i in range(k):
                ei = np.zeros(k); ei[i] = eps
                g_fd[i] = (Ea(h0 + ei) - Ea(h0 - ei)) / (2 * eps)
                H_fd[i, i] = (Ea(h0 + ei) - 2 * Ea(h0) + Ea(h0 - ei)) / (eps * eps)
                for j in range(i + 1, k):
                    ej = np.zeros(k); ej[j] = eps
                    val = (Ea(h0 + ei + ej) - Ea(h0 + ei - ej) - Ea(h0 - ei + ej) + Ea(h0 - ei - ej)) / (4 * eps * eps)
                    H_fd[i, j] = H_fd[j, i] = val
            g_th = (2.0 * s_F) / (4.0 ** k)
            H_th = ((4.0 - 2.0 * a) * G_F + (2.0 * a / m) * np.outer(s_F, s_F) - 2.0 * m * np.eye(k)) / (4.0 ** k)
            max_ea_grad_err = max(max_ea_grad_err, float(np.max(np.abs(g_fd - g_th))))
            max_ea_hess_err = max(max_ea_hess_err, float(np.max(np.abs(H_fd - H_th))))

    print(f"\nIdentity numerical verification:")
    print(f"  Max Rényi-2 identity error:        {max_renyi_err:.3e}")
    print(f"  Max log-gradient identity error:   {max_loggrad_err:.3e}")
    print(f"  Max E_alpha origin grad error:     {max_ea_grad_err:.3e}")
    print(f"  Max E_alpha origin Hess error:     {max_ea_hess_err:.3e}")
    assert max_renyi_err < 1e-14
    assert max_loggrad_err < 1e-8
    assert max_ea_grad_err < 1e-10
    assert max_ea_hess_err < 1e-6
    return dict(
        max_renyi_err=max_renyi_err,
        max_loggrad_err=max_loggrad_err,
        max_ea_grad_err=max_ea_grad_err,
        max_ea_hess_err=max_ea_hess_err,
    )


def verify_geoelim_v2_equiv():
    """Exact brute-force solution-set equivalence check for frozen geo_elim_v2.py on small formulas."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import geo_elim_v2 as gev2

    rng = np.random.default_rng(2026)
    n_tested = 0
    total_orig_sols = 0
    total_dag_sols = 0

    def add_and(cl, o, a, b): cl.extend([[-o, a], [-o, b], [o, -a, -b]])
    def add_maj(cl, o, a, b, c): cl.extend([[-o, a, b], [-o, a, c], [-o, b, c], [o, -a, -b], [o, -a, -c], [o, -b, -c]])
    def add_xor2(cl, o, a, b):
        for bo in (0, 1):
            for ba in (0, 1):
                for bb in (0, 1):
                    if (bo ^ ba ^ bb) != 0:
                        cl.append([o if bo == 0 else -o, a if ba == 0 else -a, b if bb == 0 else -b])
    def add_xor3(cl, o, a, b, c):
        for bo in (0, 1):
            for ba in (0, 1):
                for bb in (0, 1):
                    for bc in (0, 1):
                        if (bo ^ ba ^ bb ^ bc) != 0:
                            cl.append([o if bo == 0 else -o, a if ba == 0 else -a, b if bb == 0 else -b, c if bc == 0 else -c])

    def eval_dag(n, lvls, fvars, cmap, x_free):
        x = [0] * n
        for v, val in cmap.items(): x[v] = val
        for v, val in zip(fvars, x_free): x[v] = val
        for lv in lvls:
            for g in lv:
                if g.kind == "AND":
                    a = x[g.inputs[0]] if g.input_signs[0] > 0 else 1 - x[g.inputs[0]]
                    b = x[g.inputs[1]] if g.input_signs[1] > 0 else 1 - x[g.inputs[1]]
                    x[g.out] = a & b
                elif g.kind == "MAJ":
                    s = sum((x[iv] if sg > 0 else 1 - x[iv]) for iv, sg in zip(g.inputs, g.input_signs))
                    x[g.out] = 1 if s >= 2 else 0
                elif g.kind == "XOR":
                    rhs = 1 if g.const_sign < 0 else 0
                    acc = rhs
                    for iv in g.inputs: acc ^= x[iv]
                    x[g.out] = acc
                else:
                    raise ValueError(g.kind)
        return x

    def sat_all(clauses, x):
        for cl in clauses:
            if not any((x[abs(l) - 1] == 1) if l > 0 else (x[abs(l) - 1] == 0) for l in cl):
                return False
        return True

    # Test 50 diverse small circuit CNFs (8..11 primary inputs + 12..18 internal gates -> 20..29 vars, brute-forced over all 2^k primary inputs!)
    for trial in range(50):
        n_in = int(rng.integers(8, 12))
        nv = n_in
        clauses = []
        wires = list(range(1, n_in + 1))
        gate_defs = []
        # Layer 1: 8..12 random AND/MAJ/XOR2/XOR3 gates
        n_g1 = int(rng.integers(8, 13))
        for _ in range(n_g1):
            nv += 1; o = nv
            kind = int(rng.integers(0, 4))
            if kind == 0:
                a, b = rng.choice(wires, size=2, replace=False)
                add_and(clauses, o, int(a), int(b)); gate_defs.append(("AND", o, [int(a), int(b)]))
            elif kind == 1:
                a, b, c = rng.choice(wires, size=3, replace=False)
                add_maj(clauses, o, int(a), int(b), int(c)); gate_defs.append(("MAJ", o, [int(a), int(b), int(c)]))
            elif kind == 2:
                a, b = rng.choice(wires, size=2, replace=False)
                add_xor2(clauses, o, int(a), int(b)); gate_defs.append(("XOR2", o, [int(a), int(b)]))
            else:
                a, b, c = rng.choice(wires, size=3, replace=False)
                add_xor3(clauses, o, int(a), int(b), int(c)); gate_defs.append(("XOR3", o, [int(a), int(b), int(c)]))
            wires.append(o)
        # Add 3..5 output target assertions + 2..3 extra random 3-clauses on wires (can make SAT or UNSAT!)
        chosen_out = rng.choice(wires[n_in:], size=min(4, len(wires) - n_in), replace=False)
        # Evaluate a planted or random assignment to get mostly SAT + some UNSAT
        if trial % 5 != 0:
            x_ref = [0] * (nv + 1)
            for i in range(1, n_in + 1): x_ref[i] = int(rng.integers(0, 2))
            for kd, o, ins in gate_defs:
                if kd == "AND": x_ref[o] = x_ref[ins[0]] & x_ref[ins[1]]
                elif kd == "MAJ": x_ref[o] = 1 if (x_ref[ins[0]] + x_ref[ins[1]] + x_ref[ins[2]]) >= 2 else 0
                elif kd == "XOR2": x_ref[o] = x_ref[ins[0]] ^ x_ref[ins[1]]
                else: x_ref[o] = x_ref[ins[0]] ^ x_ref[ins[1]] ^ x_ref[ins[2]]
            for ow in chosen_out:
                clauses.append([int(ow)] if x_ref[int(ow)] == 1 else [-int(ow)])
        else:
            for ow in chosen_out:
                clauses.append([int(ow)] if int(rng.integers(0, 2)) == 1 else [-int(ow)])
        for _ in range(3):
            vs = rng.choice(wires, size=3, replace=False)
            clauses.append([int(v) if int(rng.integers(0, 2)) == 1 else -int(v) for v in vs])

        # Exact solution set of original CNF (every gate output is functionally determined by primary inputs!)
        orig_sols = set()
        for mask in range(1 << n_in):
            x = [0] * nv
            for i in range(n_in): x[i] = (mask >> i) & 1
            for kd, o, ins in gate_defs:
                if kd == "AND": x[o - 1] = x[ins[0] - 1] & x[ins[1] - 1]
                elif kd == "MAJ": x[o - 1] = 1 if (x[ins[0] - 1] + x[ins[1] - 1] + x[ins[2] - 1]) >= 2 else 0
                elif kd == "XOR2": x[o - 1] = x[ins[0] - 1] ^ x[ins[1] - 1]
                else: x[o - 1] = x[ins[0] - 1] ^ x[ins[1] - 1] ^ x[ins[2] - 1]
            if sat_all(clauses, x):
                orig_sols.add(tuple(x))

        # Compile with frozen geo_elim_v2 (K_lin=8, tau_J=-2.5)
        ok, lvls, fvars, cmap, rem_clauses, _, _ = gev2.run_geo_elim_v2(nv, clauses, K_lin=8, use_guard=True, tau_J=-2.5)
        dag_sols = set()
        if not ok:
            assert len(orig_sols) == 0, f"Trial {trial}: GeoElim v2 returned UNSAT but orig has {len(orig_sols)} sols!"
        else:
            for mask in range(1 << len(fvars)):
                xf = [(mask >> i) & 1 for i in range(len(fvars))]
                x = eval_dag(nv, lvls, fvars, cmap, xf)
                if sat_all(rem_clauses, x):
                    assert sat_all(clauses, x), f"Trial {trial}: DAG solution fails original CNF!"
                    dag_sols.add(tuple(x))
            assert dag_sols == orig_sols, f"Trial {trial}: Solution set mismatch! |orig|={len(orig_sols)} vs |dag|={len(dag_sols)}"
        n_tested += 1
        total_orig_sols += len(orig_sols)
        total_dag_sols += len(dag_sols)

    print(f"\nGeoElim v2 exact brute-force solution-set equivalence:")
    print(f"  Passed {n_tested}/{n_tested} circuit CNFs (exact set equality, {total_orig_sols} == {total_dag_sols} total solutions, 0 mismatches)")
    return dict(n_tested=n_tested, total_orig_sols=total_orig_sols, total_dag_sols=total_dag_sols, mismatches=0)


if __name__ == "__main__":
    reps, class_counts, orb_by_cls = census_8008()
    id_res = verify_identities()
    eq_res = verify_geoelim_v2_equiv()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "census_8008_and_equiv.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(
            total_predicates=8008,
            total_b4_orbits=len(reps),
            class_counts=class_counts,
            orbits_by_class=orb_by_cls,
            orbits=reps,
            identities=id_res,
            geoelim_v2_equiv=eq_res,
        ), f, indent=2)
    print(f"\nSaved to {out_path}")
