#!/usr/bin/env python3
"""
COLAB T4 SESSION A — Experiment 1 (Fixed-Weight Causal Isolation on Frozen DAGs)
                   + Experiment 2 (Preregistered Non-XOR Matched Controls).

Protocol invariants:
  - B = 4,096, STEPS = 120, explicit CUDA warmup outside timer, paired seeds
  - Fixed a_block = 1.0 on grouped target blocks across all 3 energies (E_sq_cl, E_sq_agg, E_lin_agg)
  - Gradient self-test < 5e-3 for ALL 3 energies on BOTH Exp 1 (XOR4) and Exp 2 (Pred-Min non-XOR)
  - Independent CPU verify_cnf against orig_clauses on every first hit
  - Exp 2 includes 1M-eval GPU random control + CaDiCaL 1.9.5 on the same VM
  - Frozen compilers copied verbatim from step1_causal_colab.py (geo_elim.py / geo_elim_v2.py untouched)
"""
from __future__ import annotations
import hashlib
import itertools
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import torch

# Ensure python-sat (CaDiCaL 1.9.5) is available on Colab VM
try:
    from pysat.solvers import Cadical195
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
    from pysat.solvers import Cadical195

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
print(f"Device: {DEVICE} ({GPU_NAME}) | PyTorch: {torch.__version__}", flush=True)

BATCH = 4096
STEPS = 120
K_LIN_V2 = 8


def emit(event, **values):
    print(event, json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


# ---------------------------------------------------------------------------
# 1. Exact Benchmark Generators (Exp 1 verbatim from step1_causal_colab.py + Exp 2)
# ---------------------------------------------------------------------------
def verify_cnf(clauses: List[List[int]], bits: np.ndarray) -> bool:
    for cl in clauses:
        if not any((bits[abs(l) - 1] == 1) if l > 0 else (bits[abs(l) - 1] == 0) for l in cl):
            return False
    return True

def _add_and(cl, o, a, b): cl.extend([[-o, a], [-o, b], [o, -a, -b]])
def _add_maj(cl, o, a, b, c): cl.extend([[-o, a, b], [-o, a, c], [-o, b, c], [o, -a, -b], [o, -a, -c], [o, -b, -c]])
def _add_xor2(cl, o, a, b, rhs=0):
    for bo in (0, 1):
        for ba in (0, 1):
            for bb in (0, 1):
                if (bo ^ ba ^ bb) != rhs:
                    cl.append([o if bo == 0 else -o, a if ba == 0 else -a, b if bb == 0 else -b])
def _add_xor3(cl, o, a, b, c, rhs=0):
    for bo in (0, 1):
        for ba in (0, 1):
            for bb in (0, 1):
                for bc in (0, 1):
                    if (bo ^ ba ^ bb ^ bc) != rhs:
                        cl.append([o if bo == 0 else -o, a if ba == 0 else -a, b if bb == 0 else -b, c if bc == 0 else -c])
def _add_xor_const(cl, o, a, rhs):
    if rhs == 0: cl.extend([[-o, a], [o, -a]])
    else: cl.extend([[o, a], [-o, -a]])
def _rol(x, r, w): return ((x << r) | (x >> (w - r))) & ((1 << w) - 1)
def _ror(x, r, w): return ((x >> r) | (x << (w - r))) & ((1 << w) - 1)

def _add_mod_add(clauses, new_var, a_bits, b_bits):
    w = len(a_bits); s_bits = []; carry = None
    for j in range(w):
        s = new_var()
        if j == 0:
            _add_xor2(clauses, s, a_bits[0], b_bits[0])
            if w > 1:
                carry = new_var(); _add_and(clauses, carry, a_bits[0], b_bits[0])
        elif j < w - 1:
            _add_xor3(clauses, s, a_bits[j], b_bits[j], carry)
            nc = new_var(); _add_maj(clauses, nc, a_bits[j], b_bits[j], carry); carry = nc
        else:
            _add_xor3(clauses, s, a_bits[j], b_bits[j], carry)
        s_bits.append(s)
    return s_bits

def sample_balanced_words(rng, n_words: int, bits: int = 16):
    total_b = n_words * bits
    lo, hi = int(round(0.40 * total_b)), int(round(0.60 * total_b))
    while True:
        ws = [int(rng.integers(0, 1 << bits)) for _ in range(n_words)]
        hw = sum(bin(w).count("1") for w in ws)
        if lo <= hw <= hi: return ws

def is_prime(n: int) -> bool:
    if n < 2: return False
    if n % 2 == 0: return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0: return False
        d += 2
    return True

def sample_unbiased_semiprimes(bits_p: int, bits_q: int, count: int = 5, seed: int = 122):
    rng = np.random.default_rng(seed)
    lo_p, hi_p = (1 << (bits_p - 1)) + 1, (1 << bits_p) - 1
    lo_q, hi_q = (1 << (bits_q - 1)) + 1, (1 << bits_q) - 1
    p_pool = [x for x in range(lo_p, hi_p + 1, 2) if is_prime(x) and 0.35 <= bin(x).count("1") / bits_p <= 0.65]
    q_pool = [x for x in range(lo_q, hi_q + 1, 2) if is_prime(x) and 0.35 <= bin(x).count("1") / bits_q <= 0.65]
    out, seen, att = [], set(), 0
    while len(out) < count and att < 5000:
        att += 1
        p = int(p_pool[int(rng.integers(0, len(p_pool)))]); q = int(q_pool[int(rng.integers(0, len(q_pool)))])
        if p == q: continue
        if p > q: p, q = q, p
        N = p * q
        if N in seen or N / (1 << N.bit_length()) > 0.88: continue
        seen.add(N); out.append((p, q, N))
    return out

def generate_factoring_cnf(N: int, bits_p: int, bits_q: int):
    clauses, nv = [], 1
    def new_var():
        nonlocal nv
        v = nv; nv += 1; return v
    odd = (N % 2 == 1)
    p_bits = [-999 if (odd and i == 0) else new_var() for i in range(bits_p)]
    q_bits = [-999 if (odd and j == 0) else new_var() for j in range(bits_q)]
    max_col = bits_p + bits_q; cols = [[] for _ in range(max_col + 2)]
    for i in range(bits_p):
        for j in range(bits_q):
            pi, qj = p_bits[i], q_bits[j]
            if pi == -999 and qj == -999: cols[i + j].append(-999)
            elif pi == -999: cols[i + j].append(qj)
            elif qj == -999: cols[i + j].append(pi)
            else: pp = new_var(); _add_and(clauses, pp, pi, qj); cols[i + j].append(pp)
    for k in range(max_col):
        tb = (N >> k) & 1; items = cols[k]
        ones = sum(1 for x in items if x == -999); vc = [x for x in items if x != -999]
        for _ in range(ones // 2): cols[k + 1].append(-999)
        cp = ones % 2
        while len(vc) >= 2:
            if len(vc) >= 3:
                a, b, cin = vc.pop(0), vc.pop(0), vc.pop(0)
                so, co = new_var(), new_var()
                _add_xor3(clauses, so, a, b, cin); _add_maj(clauses, co, a, b, cin)
                vc.append(so); cols[k + 1].append(co)
            else:
                a, b = vc.pop(0), vc.pop(0)
                so, co = new_var(), new_var()
                _add_xor2(clauses, so, a, b); _add_and(clauses, co, a, b)
                vc.append(so); cols[k + 1].append(co)
        if not vc:
            if cp != tb: clauses.extend([[1], [-1]])
        else:
            v = vc[0]
            if cp == 1: cols[k + 1].append(v); clauses.append([v] if (1 - tb) else [-v])
            else: clauses.append([v] if tb else [-v])
    for k in range(max_col, len(cols)):
        for x in cols[k]: clauses.extend([[1], [-1]] if x == -999 else [[-x]])
    if odd:
        ph = [v for v in p_bits[1:] if v > 0]; qh = [v for v in q_bits[1:] if v > 0]
        if ph: clauses.append(ph)
        if qh: clauses.append(qh)
    return nv - 1, clauses

def speck32_64_ref(pt_x, pt_y, key_words, rounds):
    mask = 0xFFFF; k = [key_words[0]]; l = [key_words[1], key_words[2], key_words[3]]
    for i in range(rounds - 1):
        ln = (((_ror(l[i], 7, 16) + k[i]) & mask) ^ i); kn = _rol(k[i], 2, 16) ^ ln
        l.append(ln); k.append(kn)
    x, y = pt_x, pt_y
    for i in range(rounds): x = ((_ror(x, 7, 16) + y) & mask) ^ k[i]; y = _rol(y, 2, 16) ^ x
    return x, y

def encode_speck32_64_kpa(rounds, key_words, num_pairs=2, seed=0):
    rng = np.random.default_rng(seed)
    pts = [(int(rng.integers(0, 65536)), int(rng.integers(0, 65536))) for _ in range(num_pairs)]
    cts = [speck32_64_ref(px, py, key_words, rounds) for px, py in pts]
    clauses, nv = [], 1
    def new_var():
        nonlocal nv
        v = nv; nv += 1; return v
    k_vars = [[new_var() for _ in range(16)]]
    l_vars = [[new_var() for _ in range(16)] for _ in range(min(3, max(0, rounds - 1)))]
    for i in range(rounds - 1):
        l_rot = [l_vars[i][(b + 7) % 16] for b in range(16)]
        s_add = _add_mod_add(clauses, new_var, l_rot, k_vars[i])
        l_next = []
        for b in range(16):
            if (i >> b) & 1: v = new_var(); _add_xor_const(clauses, v, s_add[b], 1); l_next.append(v)
            else: l_next.append(s_add[b])
        k_rot = [k_vars[i][(b - 2) % 16] for b in range(16)]
        k_next = [new_var() for _ in range(16)]
        for b in range(16): _add_xor2(clauses, k_next[b], k_rot[b], l_next[b])
        l_vars.append(l_next); k_vars.append(k_next)
    for (px, py), (cx, cy) in zip(pts, cts):
        x = [new_var() for _ in range(16)]; y = [new_var() for _ in range(16)]
        for b in range(16):
            clauses.append([x[b]] if ((px >> b) & 1) else [-x[b]])
            clauses.append([y[b]] if ((py >> b) & 1) else [-y[b]])
        for r in range(rounds):
            x_rot = [x[(b + 7) % 16] for b in range(16)]
            s_add = _add_mod_add(clauses, new_var, x_rot, y)
            nx = [new_var() for _ in range(16)]
            for b in range(16): _add_xor2(clauses, nx[b], s_add[b], k_vars[r][b])
            y_rot = [y[(b - 2) % 16] for b in range(16)]
            ny = [new_var() for _ in range(16)]
            for b in range(16): _add_xor2(clauses, ny[b], y_rot[b], nx[b])
            x, y = nx, ny
        for b in range(16):
            clauses.append([x[b]] if ((cx >> b) & 1) else [-x[b]])
            clauses.append([y[b]] if ((cy >> b) & 1) else [-y[b]])
    return nv - 1, clauses

def encode_mod_arith_cnf(k: int, seed: int = 0):
    rng = np.random.default_rng(seed); w = k // 2
    a_val, b_val, c_val, mask = sample_balanced_words(rng, 4, w)
    if mask == 0: mask = (1 << (w - 1)) | 1
    clauses, nv = [], 1
    def new_var():
        nonlocal nv
        v = nv; nv += 1; return v
    a_bits = [new_var() for _ in range(w)]; b_bits = [new_var() for _ in range(w)]; c_bits = [new_var() for _ in range(w)]
    zero_v = new_var(); clauses.append([-zero_v])
    def _encode_ma(a_b, b_b, c_b, target_y):
        cols = [[] for _ in range(k + 2)]
        for i in range(w):
            for j in range(w):
                if i + j < k:
                    pp = new_var(); _add_and(clauses, pp, a_b[i], b_b[j]); cols[i + j].append(pp)
        for i in range(w): cols[i].append(c_b[i])
        for col in range(k):
            vc = cols[col]
            while len(vc) >= 2:
                if len(vc) >= 3:
                    x, y, z = vc.pop(0), vc.pop(0), vc.pop(0)
                    so, co = new_var(), new_var()
                    _add_xor3(clauses, so, x, y, z); _add_maj(clauses, co, x, y, z)
                    vc.append(so)
                    if col + 1 < k: cols[col + 1].append(co)
                else:
                    x, y = vc.pop(0), vc.pop(0)
                    so, co = new_var(), new_var()
                    _add_xor2(clauses, so, x, y); _add_and(clauses, co, x, y)
                    vc.append(so)
                    if col + 1 < k: cols[col + 1].append(co)
            v = vc[0] if vc else zero_v
            clauses.append([v] if ((target_y >> col) & 1) else [-v])
    y1 = (a_val * b_val + c_val) & ((1 << k) - 1)
    y2 = (a_val * (b_val ^ mask) + c_val) & ((1 << k) - 1)
    bm_bits = []
    for i in range(w):
        if (mask >> i) & 1:
            v = new_var(); clauses.extend([[v, b_bits[i]], [-v, -b_bits[i]]]); bm_bits.append(v)
        else: bm_bits.append(b_bits[i])
    _encode_ma(a_bits, b_bits, c_bits, y1)
    _encode_ma(a_bits, bm_bits, c_bits, y2)
    return nv - 1, clauses


# ---------------------------------------------------------------------------
# 2. Frozen Compilers (VERBATIM from step1_causal_colab.py)
# ---------------------------------------------------------------------------
class MixedNode:
    def __init__(self, kind, out, inputs, input_signs, const_sign=1.0):
        self.kind, self.out, self.inputs, self.input_signs, self.const_sign = kind, out, inputs, input_signs, const_sign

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
                if lb <= la: continue
                for lc in adj[la].intersection(adj[lb]):
                    if lc <= lb: continue
                    req = [frozenset([on, la, lb]), frozenset([on, la, lc]), frozenset([on, lb, lc]),
                           frozenset([op, -la, -lb]), frozenset([op, -la, -lc]), frozenset([op, -lb, -lc])]
                    if all(r in ci_map for r in req):
                        nl_gates.append((MixedNode("MAJ", ov, [abs(la)-1, abs(lb)-1, abs(lc)-1], [1.0 if la>0 else -1.0, 1.0 if lb>0 else -1.0, 1.0 if lc>0 else -1.0]), {ci_map[r] for r in req}))
                        seen_nl.add(ov); found = True; break
                if found: break
    xor_eqs = []
    for vt, idxs in by_vars.items():
        k = len(vt)
        if k < 2 or k > max_xor_len or len(idxs) < (1 << (k - 1)): continue
        forb = {0: [], 1: []}
        for i in idxs:
            lm = {abs(l) - 1: (0 if l > 0 else 1) for l in uq_sets[i]}
            bits = tuple(lm[v] for v in vt)
            forb[sum(bits) % 2].append((i, bits))
        need = 1 << (k - 1)
        for bp in (0, 1):
            ent = forb[bp]
            if len({b for _, b in ent}) == need:
                xor_eqs.append((list(vt), 1 - bp, {i for i, _ in ent}))
    return True, fixed, nl_gates, xor_eqs, uq_clauses

def _toposort_nodes(nodes: List[MixedNode]):
    by_out = {g.out: g for g in nodes}; st, lvl_of = {}, {}
    def dfs(v):
        if v not in by_out: return 0
        s = st.get(v, 0)
        if s == 1: return -1
        if s == 2: return lvl_of[v]
        st[v] = 1; mx = 0
        for iv in by_out[v].inputs:
            r = dfs(iv)
            if r < 0: return -1
            if r > mx: mx = r
        st[v] = 2; lvl_of[v] = mx + 1; return mx + 1
    ml = 0
    for g in nodes:
        r = dfs(g.out)
        if r < 0: return None
        if r > ml: ml = r
    lvls = [[] for _ in range(ml)]
    for g in nodes: lvls[lvl_of[g.out] - 1].append(g)
    return lvls

def eval_static_geo(n, levels, free_vars, const_map, rem_clauses):
    d = len(free_vars)
    if d == 0 or not rem_clauses:
        return {"d_free": float(d), "log10_J_min": 0.0, "log10_J_p5": 0.0, "static_dead_frac": 0.0}
    nu0 = (0.85 ** 2) / 3.0
    ve = np.full(n, 1.0, dtype=np.float64); J2 = np.zeros((n, d), dtype=np.float64)
    for j, v in enumerate(free_vars): ve[v] = nu0; J2[v, j] = 1.0
    for lv in levels:
        for g in lv:
            if g.kind == "AND":
                a, b = g.inputs; va, vb = ve[a], ve[b]
                ve[g.out] = 0.25 * (1.0 + va + vb + va * vb)
                J2[g.out] = (0.25 * (1.0 + vb)) * J2[a] + (0.25 * (1.0 + va)) * J2[b]
            elif g.kind == "MAJ":
                a, b, c = g.inputs; va, vb, vc = ve[a], ve[b], ve[c]
                ve[g.out] = 0.25 * (va + vb + vc + va * vb * vc)
                J2[g.out] = (0.25 * (1.0 + vb * vc)) * J2[a] + (0.25 * (1.0 + va * vc)) * J2[b] + (0.25 * (1.0 + va * vb)) * J2[c]
            elif g.kind == "XOR":
                ivs = g.inputs; vs = [ve[iv] for iv in ivs]
                ve[g.out] = float(np.prod(vs)) if vs else 1.0
                acc = np.zeros(d, dtype=np.float64)
                for p, iv in enumerate(ivs):
                    g2 = 1.0
                    for q, vv in enumerate(vs):
                        if q != p: g2 *= vv
                    acc += g2 * J2[iv]
                J2[g.out] = acc
    gv2 = np.zeros(d, dtype=np.float64)
    for cl in rem_clauses:
        sc = 2.0 ** (-len(cl)); w = (2.0 * sc * sc) ** 2
        for l in cl: gv2 += w * J2[abs(l) - 1]
    J_rms = np.sqrt(np.maximum(gv2, 1e-30)); logJ = np.log10(np.maximum(J_rms, 1e-15))
    return {"d_free": float(d), "log10_J_min": float(np.min(logJ)), "log10_J_p5": float(np.percentile(logJ, 5)), "static_dead_frac": float(np.mean(J_rms < 1e-3))}

def compile_gatedag_clean(n: int, clauses: List[List[int]]):
    cs, seen = [], set()
    for cl in clauses:
        fs = frozenset(cl)
        if fs not in seen: seen.add(fs); cs.append(fs)
    ci_map = {fs: i for i, fs in enumerate(cs)}
    by_v, pos_p = defaultdict(list), defaultdict(list)
    for i, fs in enumerate(cs):
        by_v[tuple(sorted(abs(l) - 1 for l in fs))].append(i)
        if len(fs) == 3:
            ls = list(fs)
            for j in range(3):
                r = sorted([ls[k] for k in range(3) if k != j])
                pos_p[ls[j]].append((r[0], r[1], i))
    cands = []
    for i, fs in enumerate(cs):
        if len(fs) != 3: continue
        ls = list(fs)
        for pi in range(3):
            ol = ls[pi]
            if ol < 0: continue
            ot = [ls[j] for j in range(3) if j != pi]
            la, lb = -ot[0], -ot[1]
            c1, c2 = frozenset([-ol, la]), frozenset([-ol, lb])
            if c1 in ci_map and c2 in ci_map:
                cands.append((MixedNode("AND", ol - 1, [abs(la)-1, abs(lb)-1], [1.0 if la>0 else -1.0, 1.0 if lb>0 else -1.0]), {i, ci_map[c1], ci_map[c2]}))
    for ov in range(n):
        op, on = ov + 1, -(ov + 1); npairs = pos_p.get(on, [])
        if len(npairs) < 3: continue
        adj = defaultdict(set)
        for u, v, _ in npairs: adj[u].add(v); adj[v].add(u)
        found = False
        for la in list(adj.keys()):
            if found: break
            for lb in adj[la]:
                if lb <= la: continue
                for lc in adj[la].intersection(adj[lb]):
                    if lc <= lb: continue
                    req = [frozenset([on, la, lb]), frozenset([on, la, lc]), frozenset([on, lb, lc]),
                           frozenset([op, -la, -lb]), frozenset([op, -la, -lc]), frozenset([op, -lb, -lc])]
                    if all(r in ci_map for r in req):
                        cands.append((MixedNode("MAJ", ov, [abs(la)-1, abs(lb)-1, abs(lc)-1], [1.0 if la>0 else -1.0, 1.0 if lb>0 else -1.0, 1.0 if lc>0 else -1.0]), {ci_map[r] for r in req}))
                        found = True; break
                if found: break
    for vt, idxs in by_v.items():
        k = len(vt)
        if k not in (3, 4) or len(idxs) < (1 << (k - 1)): continue
        forb = {0: [], 1: []}
        for i in idxs:
            lm = {abs(l) - 1: (0 if l > 0 else 1) for l in cs[i]}
            bits = tuple(lm[v] for v in vt)
            forb[sum(bits) % 2].append((i, bits))
        need = 1 << (k - 1)
        for bp in (0, 1):
            ent = forb[bp]
            if len({b for _, b in ent}) == need:
                ov = max(vt); ivs = [v for v in vt if v != ov]
                cands.append((MixedNode("XOR", ov, ivs, [1.0]*len(ivs), 1.0 if (1 - bp) == 0 else -1.0), {i for i, _ in ent}))
    cands.sort(key=lambda x: (x[0].out, 0 if x[0].kind != "XOR" else 1))
    acc, defv, cmap, deps = [], set(), {}, {}
    for nd, cis in cands:
        if nd.out in defv or any(c in cmap for c in cis): continue
        it = set(nd.inputs)
        for iv in nd.inputs:
            if iv in deps: it |= deps[iv]
        if nd.out in it: continue
        acc.append(nd); defv.add(nd.out)
        for c in cis: cmap[c] = nd.out
        deps[nd.out] = it
    lvls = _toposort_nodes(acc)
    rem = [list(cs[i]) for i in range(len(cs)) if i not in cmap]
    const_m, frem = {}, []
    for cl in rem:
        if len(cl) == 1 and (abs(cl[0]) - 1) not in defv: const_m[abs(cl[0]) - 1] = 1 if cl[0] > 0 else 0
        else: frem.append(cl)
    fvars = [v for v in range(n) if v not in defv and v not in const_m]
    return True, lvls, fvars, const_m, frem, eval_static_geo(n, lvls, fvars, const_m, frem)

def compile_frozen_dag(n: int, clauses: List[List[int]], mode: str):
    if mode == "gatedag_clean":
        return compile_gatedag_clean(n, clauses)
    ok, fixed, nl_gates, xor_eqs, uq_clauses = extract_all_structures(n, clauses, max_xor_len=4)
    assert ok
    if mode == "geo_full": K_lin, reabsorb_xors, use_guard = math.inf, True, False
    elif mode == "v1_frozen": K_lin, reabsorb_xors, use_guard = 4, True, True
    elif mode == "v2_guarded": K_lin, reabsorb_xors, use_guard = K_LIN_V2, False, True
    else: raise ValueError(mode)
    tau_J = -2.5
    vm_all = (1 << n) - 1; nl_out_set = {g.out for g, _ in nl_gates}
    orig_xm = [(((rhs & 1) << n) ^ sum(1 << v for v in vs), cis) for vs, rhs, cis in xor_eqs]
    pivots = [(v, (val << n) | (1 << v)) for v, val in fixed.items()]
    rows = [m for m, _ in orig_xm if m != 0]
    while rows:
        rows = [r for r in rows if r != 0]
        if not rows: break
        rows.sort(key=lambda r: bin(r & vm_all).count("1"))
        chosen = None
        for r_idx, cr in enumerate(rows):
            if bin(cr & vm_all).count("1") - 1 > K_lin: break
            vm = cr & vm_all; cv = [v for v in range(n) if (vm >> v) & 1]
            cv.sort(key=lambda v: (1 if v in nl_out_set else 0, sum(1 for _, pm in pivots if (pm >> v) & 1)*3 + sum(1 for r in rows if (r >> v) & 1)))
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
        else: xor_nodes.append(MixedNode("XOR", pv, ivs, [1.0]*len(ivs), 1.0 if rhs == 0 else -1.0))
    cons_x = set()
    for m, cis in orig_xm:
        cm = m
        for pv, pm in pivots:
            if (cm >> pv) & 1: cm ^= pm
        if cm == 0: cons_x |= cis
    def _brem(cs):
        out = []
        for i, cl in enumerate(uq_clauses):
            if i in cs: continue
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
    cn, cc, cf = list(xor_nodes), set(cons_x), list(base_free)
    cr = _brem(cc); clv = _toposort_nodes(cn); cgeo = eval_static_geo(n, clv, cf, const_map, cr)
    cfs = set(cf); avail = [(g, cis) for g, cis in nl_gates if (g.out in cfs) and not (cis & cc)]
    if reabsorb_xors:
        uo = {g.out for g, _ in avail}
        for vs, rhs, cis in xor_eqs:
            if cis & cc: continue
            fvi = [v for v in vs if v in cfs and v not in uo]
            if not fvi: continue
            ov = max(fvi); ivs = [v for v in vs if v != ov and v not in const_map]
            ar = rhs
            for v in vs:
                if v in const_map: ar ^= const_map[v]
            if 1 <= len(ivs) <= 3: avail.append((MixedNode("XOR", ov, ivs, [1.0]*len(ivs), 1.0 if ar == 0 else -1.0), cis)); uo.add(ov)
    abo = {g.out: g for g, _ in avail}; ndep = {}
    def _gd(v, vis):
        if v not in abo: return 0
        if v in ndep: return ndep[v]
        if v in vis: return 999
        vis.add(v); dv = 1 + max((_gd(iv, vis) for iv in abo[v].inputs), default=0); vis.remove(v)
        ndep[v] = dv; return dv
    for g, _ in avail: _gd(g.out, set())
    waves = defaultdict(list)
    for g, cis in avail: waves[ndep[g.out]].append((g, cis))
    for wd in sorted(waves.keys()):
        ac, tn = [], list(cn)
        for g, cis in waves[wd]:
            if _toposort_nodes(tn + [g]) is not None: tn.append(g); ac.append((g, cis))
        if not ac: continue
        tn2 = cn + [g for g, _ in ac]; tlv = _toposort_nodes(tn2)
        tc = cc | set().union(*(cis for _, cis in ac)); tf = [v for v in cf if v not in {g.out for g, _ in ac}]; tr = _brem(tc)
        if tlv is not None and tr is not None:
            tg = eval_static_geo(n, tlv, tf, const_map, tr)
            if (not use_guard) or (tg["log10_J_min"] >= tau_J and tg["static_dead_frac"] == 0.0):
                cn, clv, cc, cf, cr, cgeo = tn2, tlv, tc, tf, tr, tg; continue
        for g, cis in ac:
            tn2 = cn + [g]; tlv = _toposort_nodes(tn2)
            if tlv is None: continue
            tc = cc | cis; tf = [v for v in cf if v != g.out]; tr = _brem(tc)
            if tr is None: continue
            tg = eval_static_geo(n, tlv, tf, const_map, tr)
            if (not use_guard) or (tg["log10_J_min"] >= tau_J and tg["static_dead_frac"] == 0.0):
                cn, clv, cc, cf, cr, cgeo = tn2, tlv, tc, tf, tr, tg
    return True, clv, cf, const_map, cr, cgeo


# ---------------------------------------------------------------------------
# 3. Experiment 2 Generator (VERBATIM from exp2_design_cpu.py)
# ---------------------------------------------------------------------------
def _get_pred_sets():
    all_c = np.array(list(itertools.product([1, -1], repeat=4)), dtype=np.int8)
    S_min = [tuple(int(x) for x in v) for v in all_c if int(np.sum(v)) == 0]
    F_min = [tuple(int(x) for x in v) for v in all_c if int(np.sum(v)) != 0]
    S_sad = [(1,1,1,1), (-1,-1,-1,-1), (1,1,-1,-1), (-1,-1,1,1), (1,1,-1,1), (-1,-1,1,-1)]
    S_sad_set = set(S_sad)
    F_sad = [tuple(int(x) for x in v) for v in all_c if tuple(int(x) for x in v) not in S_sad_set]
    S_grd_set = {tuple(int(x) for x in v) for v in all_c if int(np.sum(v == 1)) >= 3}
    S_grd_set.add((1, 1, -1, -1))
    S_grd = sorted(S_grd_set)
    F_grd = [tuple(int(x) for x in v) for v in all_c if tuple(int(x) for x in v) not in S_grd_set]
    return {"Pred-Min": (S_min, F_min), "Pred-Saddle": (S_sad, F_sad), "Pred-Grad": (S_grd, F_grd)}

PRED_SETS = _get_pred_sets()

def _add_and_signed(clauses, o, a, sa, b, sb):
    la = a if sa > 0 else -a; lb = b if sb > 0 else -b
    clauses.extend([[-o, la], [-o, lb], [o, -la, -lb]])

def _add_maj_signed(clauses, o, a, sa, b, sb, c, sc):
    la = a if sa > 0 else -a; lb = b if sb > 0 else -b; lc = c if sc > 0 else -c
    clauses.extend([[-o, la, lb], [-o, la, lc], [-o, lb, lc], [o, -la, -lb], [o, -la, -lc], [o, -lb, -lc]])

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

def generate_exp2_instance(variant: str, seed: int, d: int = 22, n_l1: int = 30, n_l2: int = 48, n_blocks: int = 24):
    rng = np.random.default_rng(seed)
    lo_hw, hi_hw = int(round(0.40 * d)), int(round(0.60 * d))
    while True:
        x_star = rng.integers(0, 2, size=d, dtype=np.int8)
        if lo_hw <= int(np.sum(x_star)) <= hi_hw: break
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
    target_idxs = [int(rng.integers(0, 6)) for _ in range(n_blocks)]

    sigma_star = 1 - 2 * x_all.astype(np.int8)
    rem_clauses = []
    blocks_cidxs = []
    grpA_wires, grpB_wires = set(), set()
    for (vt, grp), tidx in zip(all_tups, target_idxs):
        pname = ("Pred-Min" if grp == "A" else "Pred-Saddle") if variant == "Mixed" else variant
        S_list, F_list = PRED_SETS[pname]
        s_target = S_list[tidx]
        pol = tuple(int(s_target[j]) * int(sigma_star[vt[j]]) for j in range(4))
        cidxs = []
        for fv in F_list:
            fvp = tuple(int(pol[j]) * int(fv[j]) for j in range(4))
            cidxs.append(len(rem_clauses))
            rem_clauses.append([int((vt[j] + 1) * fvp[j]) for j in range(4)])
        blocks_cidxs.append((vt, cidxs))
        if grp == "A": grpA_wires.update(vt)
        else: grpB_wires.update(vt)

    orig_clauses = dag_clauses + rem_clauses
    assert verify_cnf(orig_clauses, x_all), "Planted solution failed orig_clauses!"
    return n_tot, orig_clauses, [lv1_nodes, lv2_nodes], list(range(d)), {}, rem_clauses, blocks_cidxs, sorted(grpA_wires), sorted(grpB_wires)


# ---------------------------------------------------------------------------
# 4. General Canonical Block Energy GPU Engine (E_sq_cl, E_sq_agg, E_lin_agg)
# ---------------------------------------------------------------------------
def extract_xor_k34_blocks(rem_clauses: List[List[int]]):
    """Extract disjoint XOR(k>=3) blocks as list of (vt, cidxs_list), identical to Step 1."""
    uq_sets = [frozenset(cl) for cl in rem_clauses]
    by_vars = defaultdict(list)
    for i, fs in enumerate(uq_sets):
        by_vars[tuple(sorted(abs(l) - 1 for l in fs))].append(i)
    used = set()
    blocks = []
    for vt, idxs in sorted(by_vars.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        k = len(vt)
        if k < 3 or k > 5 or len(idxs) < (1 << (k - 1)): continue
        forb = {0: {}, 1: {}}
        for i in idxs:
            if i in used: continue
            lm = {abs(l) - 1: (0 if l > 0 else 1) for l in uq_sets[i]}
            bits = tuple(lm[v] for v in vt)
            forb[sum(bits) % 2][bits] = i
        needed = 1 << (k - 1)
        for bp in (0, 1):
            if len(forb[bp]) == needed:
                cidxs = sorted(forb[bp].values())
                blocks.append((vt, cidxs))
                used.update(cidxs)
    return blocks


class GeneralBlockMixedDAG:
    """
    Holds ONE frozen compiled MixedDAG and evaluates energy/gradient for ANY list of
    disjoint canonical multi-clause target blocks under:
      - energy='E_sq_cl':  sum_{v in F_b} a_{b,v} K_v(h)^2       (with a=1.0 fixed on target blocks!)
      - energy='E_sq_agg': sum_b a_b (sum_{v in F_b} K_v(h))^2   (with a=1.0 fixed on target blocks!)
      - energy='E_lin_agg': sum_b a_b (sum_{v in F_b} K_v(h))    (with a=1.0 fixed on target blocks!)
    Non-target residual clauses (if any) use standard CNF E_sq_cl with active ERT.
    """
    def __init__(self, n: int, orig_clauses: List[List[int]], lvls, fvars, cmap, rem_clauses,
                 target_blocks: List[Tuple[Tuple[int, ...], List[int]]],
                 wire_groups: Optional[Dict[str, List[int]]] = None):
        self.n, self.orig_clauses = n, orig_clauses
        self.lvls, self.fvars, self.cmap, self.rem_clauses = lvls, fvars, cmap, rem_clauses
        self.d, self.m_orig_rem = len(fvars), len(rem_clauses)
        self.num_levels = len(lvls)
        self.target_blocks = target_blocks
        self.graph_sig = hashlib.sha256(repr((
            tuple(fvars), tuple(sorted(cmap.items())),
            tuple((g.kind, g.out, tuple(g.inputs), tuple(g.input_signs), g.const_sign) for lv in lvls for g in lv),
            tuple(tuple(c) for c in rem_clauses),
        )).encode()).hexdigest()

        self.free_t = torch.tensor(fvars, dtype=torch.long, device=DEVICE)
        cs = np.ones(n, dtype=np.float32); cb = np.zeros(n, dtype=np.int8)
        for v, val in cmap.items(): cb[v] = val; cs[v] = 1.0 if val == 0 else -1.0
        self.const_sigma = torch.tensor(cs, dtype=torch.float32, device=DEVICE)
        self.const_bits = torch.tensor(cb, dtype=torch.int8, device=DEVICE)

        # Pack DAG levels (verbatim fast format)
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
                    torch.tensor((xcs < 0).astype(np.int8), dtype=torch.int8, device=DEVICE),
                )
            if x2s:
                xcs = np.array([g.const_sign for g in x2s], dtype=np.float32)
                pk["XOR2"] = (
                    torch.tensor([g.out for g in x2s], dtype=torch.long, device=DEVICE),
                    torch.tensor([g.inputs[0] for g in x2s], dtype=torch.long, device=DEVICE),
                    torch.tensor([g.inputs[1] for g in x2s], dtype=torch.long, device=DEVICE),
                    torch.tensor(xcs, dtype=torch.float32, device=DEVICE),
                    torch.tensor((xcs < 0).astype(np.int8), dtype=torch.int8, device=DEVICE),
                )
            if xks:
                mk = max(len(g.inputs) for g in xks); G = len(xks)
                xo = np.array([g.out for g in xks], dtype=np.int64)
                xcs = np.array([g.const_sign for g in xks], dtype=np.float32)
                xcb = (xcs < 0).astype(np.int8)
                xi = np.zeros((G, mk), dtype=np.int64); xm = np.zeros((G, mk), dtype=np.bool_)
                for r, g in enumerate(xks):
                    for p, iv in enumerate(g.inputs): xi[r, p] = iv; xm[r, p] = True
                xi_t = torch.tensor(xi, dtype=torch.long, device=DEVICE)
                xm_t = torch.tensor(xm, dtype=torch.bool, device=DEVICE)
                pk["XORK"] = (
                    torch.tensor(xo, dtype=torch.long, device=DEVICE),
                    xi_t, xm_t, xm_t.to(torch.float32), xi_t.reshape(-1),
                    torch.tensor(xcs, dtype=torch.float32, device=DEVICE),
                    torch.tensor(xcb, dtype=torch.int8, device=DEVICE), G, mk,
                )
            self.gpu_levels.append(pk)

        # Wire tracking groups
        self.wire_groups_t = {}
        if wire_groups:
            for k_nm, wlist in wire_groups.items():
                if wlist:
                    self.wire_groups_t[k_nm] = torch.tensor(sorted(set(wlist)), dtype=torch.long, device=DEVICE)
        blk_wires = sorted({v for vt, _ in target_blocks for v in vt})
        if blk_wires and "blk" not in self.wire_groups_t:
            self.wire_groups_t["blk"] = torch.tensor(blk_wires, dtype=torch.long, device=DEVICE)

        # Split rem_clauses into target-block clauses and non-target ("other") clauses
        blk_cidx_set = set()
        blk_clauses, cl_to_blk = [], []
        for bi, (_, cidxs) in enumerate(target_blocks):
            for ci in cidxs:
                blk_cidx_set.add(ci)
                blk_clauses.append(rem_clauses[ci])
                cl_to_blk.append(bi)
        other_clauses = [rem_clauses[i] for i in range(len(rem_clauses)) if i not in blk_cidx_set]

        self.n_blk = len(target_blocks)
        self.m_blk_cl = len(blk_clauses)
        self.m_oth_cl = len(other_clauses)

        self.blk_cv, self.blk_cs, _, self.blk_csc, self.blk_ck = self._pack_cnf(blk_clauses)
        self.cl_to_blk_t = torch.tensor(cl_to_blk, dtype=torch.long, device=DEVICE) if cl_to_blk else None
        self.oth_cv, self.oth_cs, _, self.oth_csc, self.oth_ck = self._pack_cnf(other_clauses)

        # Pack original CNF and full rem_clauses for exact verification
        mo, ko = len(orig_clauses), max(len(c) for c in orig_clauses)
        ov = np.zeros((mo, ko), dtype=np.int64); os_ = np.zeros((mo, ko), dtype=np.int8)
        for i, cl in enumerate(orig_clauses):
            for j, l in enumerate(cl): ov[i, j] = abs(l) - 1; os_[i, j] = 1 if l > 0 else -1
        self.orig_v = torch.tensor(ov, dtype=torch.long, device=DEVICE)
        self.orig_s = torch.tensor(os_, dtype=torch.int8, device=DEVICE)
        self.rem_v_all, _, self.rem_s_i8_all, _, _ = self._pack_cnf(rem_clauses)

    def _pack_cnf(self, cls: List[List[int]]):
        m = len(cls); k = max((len(c) for c in cls), default=1)
        va = np.zeros((m, k), dtype=np.int64); sa = np.zeros((m, k), dtype=np.float32); sca = np.ones(m, dtype=np.float32)
        for i, cl in enumerate(cls):
            sca[i] = 2.0 ** (-len(cl))
            for j, l in enumerate(cl): va[i, j] = abs(l) - 1; sa[i, j] = 1.0 if l > 0 else -1.0
        return (
            torch.tensor(va, dtype=torch.long, device=DEVICE),
            torch.tensor(sa, dtype=torch.float32, device=DEVICE),
            torch.tensor(sa.astype(np.int8), dtype=torch.int8, device=DEVICE),
            torch.tensor(sca, dtype=torch.float32, device=DEVICE),
            k,
        )

    def weight_layout(self, energy: str):
        """Returns (m_tot, n_blk_weights, ert_mask_t) where target blocks have ert_mask=0 (a_block=1.0 fixed!)."""
        nb_w = self.m_blk_cl if energy == "E_sq_cl" else self.n_blk
        m_tot = nb_w + self.m_oth_cl
        mask = torch.zeros(m_tot, dtype=torch.float32, device=DEVICE)
        if self.m_oth_cl > 0:
            mask[nb_w:] = 1.0
        return m_tot, nb_w, mask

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
                x[:, o] = ((torch.where(s0 > 0, x[:, i0], 1 - x[:, i0]) + torch.where(s1 > 0, x[:, i1], 1 - x[:, i1]) + torch.where(s2 > 0, x[:, i2], 1 - x[:, i2])) >= 2).to(torch.int8)
            if "XOR1" in pk:
                xo, i0, _, xcb = pk["XOR1"]; x[:, xo] = x[:, i0] ^ xcb.unsqueeze(0)
            if "XOR2" in pk:
                xo, i0, i1, _, xcb = pk["XOR2"]; x[:, xo] = x[:, i0] ^ x[:, i1] ^ xcb.unsqueeze(0)
            if "XORK" in pk:
                xo, xi, xm, _, _, _, xcb, _, _ = pk["XORK"]
                xv_in = x[:, xi] * xm.unsqueeze(0).to(torch.int8)
                x[:, xo] = (xv_in.sum(dim=2).to(torch.int8) + xcb.unsqueeze(0)) & 1
        rv = x[:, self.rem_v_all]
        ok_rem = (((self.rem_s_i8_all.unsqueeze(0) > 0) & (rv == 1)) | ((self.rem_s_i8_all.unsqueeze(0) < 0) & (rv == 0))).any(dim=2).all(dim=1)
        if not ok_rem.any(): return ok_rem, x
        idxs = torch.nonzero(ok_rem, as_tuple=False).squeeze(1)
        xv = x[idxs][:, self.orig_v]
        ok_sub = (((self.orig_s.unsqueeze(0) > 0) & (xv == 1)) | ((self.orig_s.unsqueeze(0) < 0) & (xv == 0))).any(dim=2).all(dim=1)
        out = torch.zeros(B, dtype=torch.bool, device=DEVICE); out[idxs] = ok_sub
        return out, x

    @torch.no_grad()
    def check(self, s_free):
        return self.check_bits((s_free < 0.0).to(torch.int8))

    @torch.no_grad()
    def eval_energy(self, energy: str, s_free, a):
        B = s_free.shape[0]
        sigma, caches = self.forward_wires(s_free)
        gs = torch.zeros((B, self.n), dtype=torch.float32, device=DEVICE)
        E_tot = torch.zeros(B, dtype=torch.float32, device=DEVICE)
        v_sq_parts = []
        off = 0

        # 1. Target canonical blocks under E_sq_cl, E_sq_agg, or E_lin_agg
        if self.m_blk_cl > 0:
            factors = 1.0 + self.blk_cs.unsqueeze(0) * sigma[:, self.blk_cv]
            K = self.blk_csc.unsqueeze(0) * factors.prod(dim=2)  # (B, m_blk_cl)
            if energy == "E_sq_cl":
                a_b = a[:, off : off + self.m_blk_cl]; off += self.m_blk_cl
                K2 = K * K
                E_tot.add_((a_b * K2).sum(dim=1))
                v_sq_parts.append(K2)
                bw = -2.0 * self.blk_csc.unsqueeze(0) * a_b * K
            else:
                a_b = a[:, off : off + self.n_blk]; off += self.n_blk
                S_b = torch.zeros((B, self.n_blk), dtype=torch.float32, device=DEVICE)
                S_b.index_add_(1, self.cl_to_blk_t, K)
                if energy == "E_sq_agg":
                    S2 = S_b * S_b
                    E_tot.add_((a_b * S2).sum(dim=1))
                    v_sq_parts.append(S2)
                    bw = -2.0 * self.blk_csc.unsqueeze(0) * (a_b * S_b)[:, self.cl_to_blk_t]
                elif energy == "E_lin_agg":
                    E_tot.add_((a_b * S_b).sum(dim=1))
                    v_sq_parts.append(S_b * S_b)
                    bw = -1.0 * self.blk_csc.unsqueeze(0) * a_b[:, self.cl_to_blk_t]
                else:
                    raise ValueError(energy)
            ones_c = torch.ones((B, self.m_blk_cl, 1), dtype=torch.float32, device=DEVICE)
            pref = torch.cat([ones_c, torch.cumprod(factors[:, :, :-1], dim=2)], dim=2)
            suff = torch.cat([torch.flip(torch.cumprod(torch.flip(factors[:, :, 1:], [2]), dim=2), [2]), ones_c], dim=2)
            d_all = bw.unsqueeze(2) * self.blk_cs.unsqueeze(0) * (pref * suff)
            gs.index_add_(1, self.blk_cv.reshape(-1), d_all.reshape(B, -1))

        # 2. Non-target ("other") clauses: standard CNF E_sq_cl
        if self.m_oth_cl > 0:
            a_o = a[:, off : off + self.m_oth_cl]; off += self.m_oth_cl
            factors = 1.0 + self.oth_cs.unsqueeze(0) * sigma[:, self.oth_cv]
            K = self.oth_csc.unsqueeze(0) * factors.prod(dim=2)
            K2 = K * K
            E_tot.add_((a_o * K2).sum(dim=1))
            v_sq_parts.append(K2)
            bw = -2.0 * self.oth_csc.unsqueeze(0) * a_o * K
            ones_c = torch.ones((B, self.m_oth_cl, 1), dtype=torch.float32, device=DEVICE)
            pref = torch.cat([ones_c, torch.cumprod(factors[:, :, :-1], dim=2)], dim=2)
            suff = torch.cat([torch.flip(torch.cumprod(torch.flip(factors[:, :, 1:], [2]), dim=2), [2]), ones_c], dim=2)
            d_all = bw.unsqueeze(2) * self.oth_cs.unsqueeze(0) * (pref * suff)
            gs.index_add_(1, self.oth_cv.reshape(-1), d_all.reshape(B, -1))

        # 3. Backprop through frozen MixedDAG levels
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
                ones_c = torch.ones((B, G, 1), dtype=torch.float32, device=DEVICE)
                pref = torch.cat([ones_c, torch.cumprod(vals[:, :, :-1], dim=2)], dim=2)
                suff = torch.cat([torch.flip(torch.cumprod(torch.flip(vals[:, :, 1:], [2]), dim=2), [2]), ones_c], dim=2)
                deriv = (go * xcs.unsqueeze(0)).unsqueeze(2) * pref * suff * xm_f.unsqueeze(0)
                gs.index_add_(1, xi_flat, deriv.reshape(B, -1))

        V_sq = torch.cat(v_sq_parts, dim=1) if v_sq_parts else torch.zeros((B, 0), device=DEVICE)
        return E_tot, V_sq, gs[:, self.free_t], sigma


@torch.no_grad()
def run_energy_gpu(dag: GeneralBlockMixedDAG, energy: str, B: int = 4096, max_steps: int = 120, dt: float = 0.12, seed: int = 42):
    m_tot, nb_w, ert_mask_1d = dag.weight_layout(energy)
    # Explicit CUDA warmup outside timer
    sw = torch.zeros((64, dag.d), dtype=torch.float32, device=DEVICE)
    aw = torch.ones((64, m_tot), dtype=torch.float32, device=DEVICE)
    dag.eval_energy(energy, sw, aw); dag.check(sw)
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    del sw, aw

    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE); gen.manual_seed(seed)
    s = torch.empty((B, dag.d), dtype=torch.float32, device=DEVICE).uniform_(-0.85, 0.85, generator=gen)
    u = torch.zeros((B, m_tot), dtype=torch.float32, device=DEVICE)
    ever = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    ok_s0 = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    first_gpu_ms, first_step, hits_s0, dead_s0 = None, -1, 0, 0.0
    dyn = {}
    stall_rate = 0.0
    ert_mask = ert_mask_1d.unsqueeze(0)

    def _snap_dyn(step_idx, sigma_t, a_t):
        rec = {}
        for gnm, wt in dag.wire_groups_t.items():
            hv = sigma_t[:, wt].abs()
            rec[f"{gnm}_lt015"] = float((hv < 0.15).float().mean().item())
            rec[f"{gnm}_lt030"] = float((hv < 0.30).float().mean().item())
            rec[f"{gnm}_med"]   = float(hv.median().item())
        if nb_w > 0:
            rec["a_blk_mean"] = float(a_t[:, :nb_w].mean().item())
        if dag.m_oth_cl > 0:
            rec["a_oth_mean"] = float(a_t[:, nb_w:].mean().item())
        dyn[str(step_idx)] = rec

    for step in range(max_steps):
        if step % 6 == 0 or step == max_steps - 1:
            ok, x_cur = dag.check(s)
            if step == 0: ok_s0 = ok.clone(); hits_s0 = int(ok.sum().item())
            newly = ok & (~ever)
            if newly.any():
                ever |= ok
                if first_step < 0:
                    if DEVICE.type == "cuda": torch.cuda.synchronize()
                    first_step = step
                    idx0 = int(torch.nonzero(newly, as_tuple=False)[0].item())
                    assert verify_cnf(dag.orig_clauses, x_cur[idx0].cpu().numpy()), "CPU VERIFY FAILED!"
                    first_gpu_ms = 1000.0 * (time.perf_counter() - t0)
        a1 = torch.exp(torch.clamp(u, -25.0, 18.0))
        _, Vsq1, ds1, sig1 = dag.eval_energy(energy, s, a1)
        if step == 0: dead_s0 = float((ds1.abs() < 1e-4).float().mean().item())
        if step in (0, 20, 60): _snap_dyn(step, sig1, a1)
        gn1 = torch.sqrt(torch.mean(ds1 * ds1, dim=1, keepdim=True) + 1e-12)
        dt1 = torch.clamp(0.35 / gn1, max=dt)
        sm = torch.clamp(s + dt1 * ds1, -1.0, 1.0)
        um = torch.clamp(u + dt1 * Vsq1 * ert_mask, -25.0, 18.0)
        a2 = torch.exp(um)
        _, Vsq2, ds2, _ = dag.eval_energy(energy, sm, a2)
        gn2 = torch.sqrt(torch.mean(ds2 * ds2, dim=1, keepdim=True) + 1e-12)
        dt2 = torch.minimum(dt1, 0.35 / gn2)
        s_next = torch.clamp(s + 0.5 * dt2 * (ds1 + ds2), -1.0, 1.0)
        if step == max_steps - 1:
            disp = torch.sqrt(torch.mean((s_next - s) ** 2, dim=1))
            stall_rate = float((disp < 1e-3).float().mean().item())
        s = s_next
        u = torch.clamp(u + 0.5 * dt2 * (Vsq1 + Vsq2) * ert_mask, -25.0, 18.0)

    a_fin = torch.exp(torch.clamp(u, -25.0, 18.0))
    sig_fin, _ = dag.forward_wires(s)
    _snap_dyn(max_steps, sig_fin, a_fin)

    if DEVICE.type == "cuda": torch.cuda.synchronize()
    gpu_ms = 1000.0 * (time.perf_counter() - t0)
    hits = int(ever.sum().item())
    hits_grad = int((ever & (~ok_s0)).sum().item())
    return {
        "hit_rate": hits / B, "hits_total": hits, "hits_s0": hits_s0, "hits_grad": hits_grad,
        "first_step": first_step, "first_gpu_ms": first_gpu_ms, "gpu_budget_ms": gpu_ms,
        "dead_s0": dead_s0, "stall_rate": stall_rate, "dyn": dyn,
    }


@torch.no_grad()
def run_random_gpu(dag: GeneralBlockMixedDAG, n_evals: int = 1000000, chunk: int = 32768, seed: int = 7000):
    xb_w = torch.randint(0, 2, (64, dag.d), dtype=torch.int8, device=DEVICE)
    dag.check_bits(xb_w)
    if DEVICE.type == "cuda": torch.cuda.synchronize()

    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE); gen.manual_seed(seed)
    hits, first_ms, done = 0, None, 0
    while done < n_evals:
        b = min(chunk, n_evals - done)
        xb = torch.randint(0, 2, (b, dag.d), dtype=torch.int8, device=DEVICE, generator=gen)
        ok, x_cur = dag.check_bits(xb)
        if ok.any():
            hits += int(ok.sum().item())
            if first_ms is None:
                if DEVICE.type == "cuda": torch.cuda.synchronize()
                idx0 = int(torch.nonzero(ok, as_tuple=False)[0].item())
                assert verify_cnf(dag.orig_clauses, x_cur[idx0].cpu().numpy()), "RANDOM CPU VERIFY FAILED!"
                first_ms = 1000.0 * (time.perf_counter() - t0)
        done += b
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    tot_ms = 1000.0 * (time.perf_counter() - t0)
    return {"n_evals": n_evals, "hits": hits, "first_ms": first_ms, "tot_ms": tot_ms}


def run_cadical(n: int, orig_clauses: List[List[int]]):
    t0 = time.perf_counter()
    with Cadical195(bootstrap_with=orig_clauses) as slv:
        sat = slv.solve()
        assert sat, "CaDiCaL returned UNSAT on satisfiable instance!"
        mdl = slv.get_model()
    ms = 1000.0 * (time.perf_counter() - t0)
    bits = np.array([1 if mdl[j] > 0 else 0 for j in range(n)], dtype=np.int8)
    assert verify_cnf(orig_clauses, bits), "CaDiCaL model failed CPU verify!"
    return {"sat": True, "ms": ms}


def selftest_dag(label: str, dag: GeneralBlockMixedDAG):
    s_t = torch.empty((4, dag.d), device=DEVICE).uniform_(-0.8, 0.8)
    for energy in ("E_sq_cl", "E_sq_agg", "E_lin_agg"):
        m_t, _, _ = dag.weight_layout(energy)
        a_t = torch.empty((4, m_t), device=DEVICE).uniform_(0.5, 2.0)
        _, _, ga, _ = dag.eval_energy(energy, s_t, a_t)
        gn = torch.zeros_like(s_t)
        for j in range(dag.d):
            sp, sm = s_t.clone(), s_t.clone(); sp[:, j] += 1e-3; sm[:, j] -= 1e-3
            Ep, _, _, _ = dag.eval_energy(energy, sp, a_t); Em, _, _, _ = dag.eval_energy(energy, sm, a_t)
            gn[:, j] = -(Ep - Em) / 2e-3
        rel = float((ga - gn).abs().max()) / max(1.0, float(ga.abs().max()))
        assert rel < 5e-3, f"Grad self-test FAILED on {label} {energy}: {rel}"
        emit("SELFTEST", label=label, energy=energy, grad_rel=rel, m_tot=m_t, n_blk=dag.n_blk)


def main():
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("A CUDA T4 is required.")
    torch.manual_seed(2026)
    emit("ENV", gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda, batch=BATCH, steps=STEPS)

    # --- Build Exp 1 instances (exact same seeds as Step 1) ---
    rng_3b = np.random.default_rng(3031)
    _ = [sample_balanced_words(rng_3b, 4, 16) for _ in range(5 + 5 + 2 + 5)]
    sp_r3 = [encode_speck32_64_kpa(3, sample_balanced_words(rng_3b, 4, 16), 2, 210 + i) for i in range(5)]
    ma16 = [encode_mod_arith_cnf(16, seed=500 + i) for i in range(5)]
    ma18 = [encode_mod_arith_cnf(18, seed=510 + i) for i in range(5)]
    f22  = [generate_factoring_cnf(N, 11, 11) for _, _, N in sample_unbiased_semiprimes(11, 11, 5, 122)]

    # Self-test 1: Exp 1 XOR4 blocks on ModArith16 v2_guarded
    ok, lv, fv, cm, rem, _ = compile_frozen_dag(*ma16[0], mode="v2_guarded")
    assert ok
    xblks = extract_xor_k34_blocks(rem)
    dag_st1 = GeneralBlockMixedDAG(ma16[0][0], ma16[0][1], lv, fv, cm, rem, xblks)
    selftest_dag("Exp1_ModArith16_v2_XOR4", dag_st1)
    del dag_st1

    # Self-test 2: Exp 2 Pred-Min non-XOR (k=4, |F|=10) blocks
    n2, oc2, lv2, fv2, cm2, rem2, blks2, wA2, wB2 = generate_exp2_instance("Pred-Min", seed=700)
    dag_st2 = GeneralBlockMixedDAG(n2, oc2, lv2, fv2, cm2, rem2, blks2, {"grpA": wA2, "grpB": wB2})
    selftest_dag("Exp2_PredMin_k4_m10", dag_st2)
    del dag_st2

    # --- EXPERIMENT 1: Pure causal isolation at fixed a_block = 1.0 ---
    exp1_plan = [
        ("ModArith16", ma16, ("v1_frozen", "v2_guarded")),
        ("ModArith18", ma18, ("v1_frozen", "v2_guarded")),
        ("Factor22",   f22,  ("v2_guarded",)),
        ("SPECK32_R3", sp_r3,("v1_frozen",)),
    ]
    for sname, insts, modes in exp1_plan:
        for i, (n, cl) in enumerate(insts):
            for mode in modes:
                t_c = time.perf_counter()
                ok, lv, fv, cm, rem, geo = compile_frozen_dag(n, cl, mode)
                assert ok
                xblks = extract_xor_k34_blocks(rem)
                xw = sorted({v for vt, _ in xblks for v in vt})
                dag = GeneralBlockMixedDAG(n, cl, lv, fv, cm, rem, xblks, {"xor": xw})
                pre_ms = 1000.0 * (time.perf_counter() - t_c)
                emit("EXP1_SPEC", suite=sname, instance=i, mode=mode, graph=dag.graph_sig,
                     m_rem=dag.m_orig_rem, lvls=dag.num_levels, pre_ms=pre_ms,
                     n_xor_blk=len(xblks), m_xor_cl=dag.m_blk_cl, m_oth_cl=dag.m_oth_cl, **geo)
                for energy in ("E_sq_cl", "E_sq_agg", "E_lin_agg"):
                    res = run_energy_gpu(dag, energy, B=BATCH, max_steps=STEPS, seed=42 + i)
                    wall_1st = (pre_ms + res["first_gpu_ms"]) if res["first_gpu_ms"] is not None else None
                    emit("EXP1_ROW", suite=sname, instance=i, mode=mode, energy=energy,
                         graph=dag.graph_sig, d_free=dag.d, m_rem=dag.m_orig_rem,
                         n_xor_blk=len(xblks), wall_1st_ms=wall_1st, **res)
                del dag

    # --- EXPERIMENT 2: Preregistered non-XOR matched controls ---
    exp2_seeds = [700, 701, 702, 703, 704]
    exp2_variants = ["Pred-Min", "Pred-Saddle", "Pred-Grad", "Mixed"]
    for var in exp2_variants:
        for i, sd in enumerate(exp2_seeds):
            n, orig_cl, lvls, fvars, cmap, rem_cl, blocks_cidxs, wA, wB = generate_exp2_instance(
                var, seed=sd, d=22, n_l1=30, n_l2=48, n_blocks=24
            )
            geo = eval_static_geo(n, lvls, fvars, cmap, rem_cl)
            dag = GeneralBlockMixedDAG(
                n, orig_cl, lvls, fvars, cmap, rem_cl, blocks_cidxs,
                {"grpA": wA, "grpB": wB, "all": sorted(set(wA) | set(wB))},
            )
            cad = run_cadical(n, orig_cl)
            rnd = run_random_gpu(dag, n_evals=1000000, seed=7000 + sd)
            emit("EXP2_CTRL", variant=var, instance=i, seed=sd, graph=dag.graph_sig,
                 n=n, m_orig=len(orig_cl), m_rem=len(rem_cl), n_blk=len(blocks_cidxs),
                 cadical_ms=cad["ms"], rand1m_hits=rnd["hits"], rand1m_ms=rnd["tot_ms"],
                 rand1m_first_ms=rnd["first_ms"], **geo)
            for energy in ("E_sq_cl", "E_sq_agg", "E_lin_agg"):
                res = run_energy_gpu(dag, energy, B=BATCH, max_steps=STEPS, seed=42 + i)
                emit("EXP2_ROW", variant=var, instance=i, seed=sd, energy=energy,
                     graph=dag.graph_sig, d_free=dag.d, m_rem=dag.m_orig_rem, **res)
            del dag

    print("SESSION_A_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
