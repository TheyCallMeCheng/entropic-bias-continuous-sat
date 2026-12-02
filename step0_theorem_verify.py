#!/usr/bin/env python3
"""
Step 0 — Exact CPU verification of gradient & Hessian identities at h = 0
for E_sq_cl, E_sq_agg, E_lin_agg on:
  - XOR2, XOR3, XOR4
  - Pred-Min (Exact-2-of-4, k=4, |F|=10)
  - Pred-Saddle (S_ctrl, k=4, |F|=10)
  - Pred-Grad (asymmetric control, k=4, |F|=10)
Also verifies SHA-256 of frozen geo_elim.py and geo_elim_v2.py.
"""
import hashlib
import itertools
import json
import os
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))

EXPECTED_SHA = {
    "geo_elim.py": "eeb9b7321a2ed52388e2354482c9b09ba0e329ff37bcea5382fd5429a7390371",
    "geo_elim_v2.py": "96ec61d2dcd70f6867ea362f394d1c342ae511dd548ec56f9bae0d0f3c0b4c86",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_hashes():
    print("=== Frozen Preprocessor SHA-256 Verification ===")
    for fname, exp in EXPECTED_SHA.items():
        got = sha256_file(os.path.join(DIR, fname))
        ok = (got == exp)
        print(f"  {fname:15s}: {got}  [{'OK' if ok else 'MISMATCH'}]")
        assert ok, f"SHA-256 mismatch on {fname}: {got} != {exp}"


def make_all_corners(k):
    return np.array(list(itertools.product([1.0, -1.0], repeat=k)), dtype=np.float64)


def make_xor_forbidden(k, parity=1):
    """Canonical XOR predicate: valid if prod(h_i) == parity; forbidden if prod(h_i) == -parity."""
    all_c = make_all_corners(k)
    prods = np.prod(all_c, axis=1)
    F = all_c[prods == -parity]
    S = all_c[prods == parity]
    return F, S


def make_pred_min():
    """Exact-2-of-4: valid if sum(h) == 0 (two +1, two -1). |S|=6, |F|=10."""
    all_c = make_all_corners(4)
    sums = np.sum(all_c, axis=1)
    S = all_c[sums == 0]
    F = all_c[sums != 0]
    assert len(S) == 6 and len(F) == 10
    return F, S


def make_pred_saddle():
    """S_ctrl = {++++, ----, ++--, --++, ++-+, --+-}, |S|=6, |F|=10."""
    S_list = [
        [ 1,  1,  1,  1],
        [-1, -1, -1, -1],
        [ 1,  1, -1, -1],
        [-1, -1,  1,  1],
        [ 1,  1, -1,  1],
        [-1, -1,  1, -1],
    ]
    S_set = {tuple(v) for v in S_list}
    all_c = make_all_corners(4)
    S = np.array([v for v in all_c if tuple(v) in S_set], dtype=np.float64)
    F = np.array([v for v in all_c if tuple(v) not in S_set], dtype=np.float64)
    assert len(S) == 6 and len(F) == 10
    return F, S


def make_pred_grad():
    """Unbalanced control: 5 vectors with >=3 '+1' plus '++--', |S|=6, |F|=10."""
    all_c = make_all_corners(4)
    S_set = {tuple(v) for v in all_c if np.sum(v == 1.0) >= 3}
    S_set.add((1.0, 1.0, -1.0, -1.0))
    S = np.array([v for v in all_c if tuple(v) in S_set], dtype=np.float64)
    F = np.array([v for v in all_c if tuple(v) not in S_set], dtype=np.float64)
    assert len(S) == 6 and len(F) == 10
    return F, S


def eval_energies(h, F):
    """
    K_v(h) = 2^{-k} * prod_i (1 + v_i h_i)
    Returns (E_sq_cl, E_sq_agg, E_lin_agg).
    """
    k = F.shape[1]
    # shape (|F|, k)
    factors = 1.0 + F * h[None, :]
    K = (2.0 ** (-k)) * np.prod(factors, axis=1)
    E_sq_cl = float(np.sum(K ** 2))
    sK = float(np.sum(K))
    E_sq_agg = sK ** 2
    E_lin_agg = sK
    return E_sq_cl, E_sq_agg, E_lin_agg


def fd_grad_hess(fn, k, eps=1e-5):
    """Central finite differences for gradient and Hessian at h=0."""
    h0 = np.zeros(k, dtype=np.float64)
    f0 = fn(h0)
    g = np.zeros(k, dtype=np.float64)
    H = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        ei = np.zeros(k); ei[i] = eps
        fp = fn(ei)
        fm = fn(-ei)
        g[i] = (fp - fm) / (2.0 * eps)
        H[i, i] = (fp - 2.0 * f0 + fm) / (eps ** 2)
    for i in range(k):
        for j in range(i + 1, k):
            ei = np.zeros(k); ei[i] = eps
            ej = np.zeros(k); ej[j] = eps
            fpp = fn(ei + ej)
            fpm = fn(ei - ej)
            fmp = fn(-ei + ej)
            fmm = fn(-ei - ej)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * eps ** 2)
    return g, H


def closed_form_at_zero(F):
    """
    Exact general closed-form gradient and Hessian at h=0 (even when sum(v) != 0):
    Let s = sum_{v in F} v, G = sum_{v in F} v v^T, m = |F|.
    K_v(0) = 2^{-k}, grad K_v(0) = 2^{-k} v, Hess K_v(0) = 2^{-k} (v v^T - I_k).
    Therefore:
    - E_lin_agg = sum K_v:
        grad(0) = 2^{-k} s
        Hess(0) = 2^{-k} (G - m I_k)
    - E_sq_agg = (sum K_v)^2:
        grad(0) = 2 (m 2^{-k}) (2^{-k} s) = 2 m 4^{-k} s
        Hess(0) = 2 (grad E_lin)(grad E_lin)^T + 2 E_lin Hess(E_lin)
                = 2 * 4^{-k} (s s^T + m (G - m I_k))
    - E_sq_cl = sum K_v^2:
        grad(K_v^2)(0) = 2 * 4^{-k} v  =>  grad(0) = 2 * 4^{-k} s
        Hess(K_v^2)(0) = 2 * 4^{-k} (v v^T + (v v^T - I_k)) = 4^{-k} (4 v v^T - 2 I_k)
        => Hess(0) = 4^{-k} (4 G - 2 m I_k)
    """
    m, k = F.shape
    s = np.sum(F, axis=0)
    G = F.T @ F
    I = np.eye(k)

    out = {}
    out["E_sq_cl"] = (
        (2.0 / (4 ** k)) * s,
        (4.0 * G - 2.0 * m * I) / (4 ** k),
    )
    out["E_sq_agg"] = (
        (2.0 * m / (4 ** k)) * s,
        (2.0 / (4 ** k)) * (np.outer(s, s) + m * (G - m * I)),
    )
    out["E_lin_agg"] = (
        (1.0 / (2 ** k)) * s,
        (G - m * I) / (2 ** k),
    )
    return s, G, out


def check_predicate(name, F, S):
    m, k = F.shape
    # Sanity check: E=0 on S, E>0 on F
    for v in S:
        e1, e2, e3 = eval_energies(v, F)
        assert abs(e1) < 1e-12 and abs(e2) < 1e-12 and abs(e3) < 1e-12
    for v in F:
        e1, e2, e3 = eval_energies(v, F)
        assert abs(e1 - 1.0) < 1e-12 and abs(e2 - 1.0) < 1e-12 and abs(e3 - 1.0) < 1e-12

    s, G, exact = closed_form_at_zero(F)
    eig_G = np.linalg.eigvalsh(G)
    s_norm = float(np.linalg.norm(s))
    balanced = (s_norm < 1e-12)
    margin = float(eig_G[0] - m / 2.0)

    print(f"\n--- {name} (k={k}, |S|={len(S)}, |F|={m}) ---")
    print(f"  sum(v) = {s.astype(int).tolist()} (balanced={balanced}), eig(G_F) = {np.round(eig_G, 6).tolist()}")
    print(f"  lambda_min(G_F) - |F|/2 = {margin:+.6f}  =>  strict_min_under_E_sq_cl = {balanced and margin > 1e-12}")

    res = {
        "name": name, "k": k, "n_valid": len(S), "n_forb": m,
        "sum_v": s.astype(int).tolist(), "balanced": balanced,
        "eig_G": [float(x) for x in eig_G],
        "margin_lambda_min_minus_m_half": margin,
        "strict_min_sq_cl": bool(balanced and margin > 1e-12),
        "energies": {},
    }

    for idx, ename in enumerate(["E_sq_cl", "E_sq_agg", "E_lin_agg"]):
        g_fd, H_fd = fd_grad_hess(lambda h, i=idx: eval_energies(h, F)[i], k)
        g_ex, H_ex = exact[ename]
        g_err = float(np.max(np.abs(g_fd - g_ex)))
        H_err = float(np.max(np.abs(H_fd - H_ex)))
        assert g_err < 1e-7, f"Grad mismatch on {name} {ename}: {g_err}"
        assert H_err < 1e-5, f"Hess mismatch on {name} {ename}: {H_err}"
        eigs = np.linalg.eigvalsh(H_ex)
        g_norm = float(np.linalg.norm(g_ex))
        if g_norm > 1e-12:
            crit = "nonzero_grad"
        elif eigs[0] > 1e-12:
            crit = "STRICT_MIN"
        elif eigs[0] < -1e-12:
            crit = "STRICT_SADDLE"
        else:
            crit = "DEGEN_ZERO_HESS"
        scale = 4 ** k if ename != "E_lin_agg" else 2 ** k
        eigs_num = np.round(eigs * scale, 6).tolist()
        print(f"  {ename:10s}: ||grad||={g_norm:.6f} (err={g_err:.1e}), "
              f"eig(H)={eigs_num}/{scale} (err={H_err:.1e})  [{crit}]")
        res["energies"][ename] = {
            "grad_norm": g_norm,
            "grad_fd_err": g_err,
            "hess_fd_err": H_err,
            "eig_H": [float(x) for x in eigs],
            "eig_H_times_scale": eigs_num,
            "scale": scale,
            "classification": crit,
        }
    return res


def main():
    verify_frozen_hashes()
    preds = [
        ("XOR2", *make_xor_forbidden(2)),
        ("XOR3", *make_xor_forbidden(3)),
        ("XOR4", *make_xor_forbidden(4)),
        ("Pred-Min (Exact-2-of-4)", *make_pred_min()),
        ("Pred-Saddle (S_ctrl)", *make_pred_saddle()),
        ("Pred-Grad (Unbalanced)", *make_pred_grad()),
    ]
    results = []
    for name, F, S in preds:
        results.append(check_predicate(name, F, S))

    # Specific assertions requested in Step 0:
    r_map = {r["name"]: r for r in results}
    # Pred-Min: eig(H_sq_cl) = {+12/256 (x3), +44/256}, eig(H_sq_agg) min = -40/256, eig(H_lin_agg) min = -2/16
    assert np.allclose(r_map["Pred-Min (Exact-2-of-4)"]["energies"]["E_sq_cl"]["eig_H_times_scale"], [12, 12, 12, 44])
    assert np.isclose(r_map["Pred-Min (Exact-2-of-4)"]["energies"]["E_sq_agg"]["eig_H_times_scale"][0], -40.0)
    assert np.isclose(r_map["Pred-Min (Exact-2-of-4)"]["energies"]["E_lin_agg"]["eig_H_times_scale"][0], -2.0)
    # Pred-Saddle: grad=0, eig_min(H_sq_cl) <= -4/256
    assert r_map["Pred-Saddle (S_ctrl)"]["energies"]["E_sq_cl"]["grad_norm"] < 1e-12
    assert r_map["Pred-Saddle (S_ctrl)"]["energies"]["E_sq_cl"]["eig_H_times_scale"][0] <= -4.0 + 1e-9
    # Pred-Grad: ||grad|| > 0
    assert r_map["Pred-Grad (Unbalanced)"]["energies"]["E_sq_cl"]["grad_norm"] > 0.0
    # E_sq_agg & E_lin_agg NEVER strict min
    for r in results:
        assert r["energies"]["E_sq_agg"]["classification"] != "STRICT_MIN"
        assert r["energies"]["E_lin_agg"]["classification"] != "STRICT_MIN"

    print("\nALL STEP 0 THEOREM IDENTITIES & ASSERTIONS PASSED EXACTLY.")
    out_path = os.path.join(DIR, "results", "step0_theorem_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
