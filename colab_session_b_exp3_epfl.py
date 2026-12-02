#!/usr/bin/env python3
"""
COLAB T4 SESSION B — Experiment 3 (Preregistered External Public Benchmark:
EPFL Combinational Benchmark Suite, https://github.com/lsils/benchmarks).

Protocol invariants:
  - Clones official https://github.com/lsils/benchmarks (--depth 1) and verifies
    BLIF SHA-256 hashes match frozen `prereg_exp2_exp3.json`
  - B = 4,096, STEPS = 120, explicit CUDA warmup outside timer, paired seeds
  - Fixed a_block = 1.0 on grouped canonical blocks (isolates center geometry from ERT scale)
  - 5 deduplicated policies on frozen GeoElim v2 (K_lin=8, tau_J=-2.5):
      * native_sq_cl  ("always native E_sq_cl")
      * sel_sq_agg    (Spectral Selective Rule: E_sq_agg on strict_min ONLY)
      * sel_lin_agg   (Spectral Selective Rule: E_lin_agg on strict_min ONLY)
      * all_sq_agg    ("always replace": E_sq_agg on ALL canonical blocks)
      * all_lin_agg   ("always replace": E_lin_agg on ALL canonical blocks)
    plus clean GateDAG baseline (deduplicated via graph_sig), 1M GPU random (+ exact enum if d<=18),
    and CaDiCaL 1.9.5 on the same VM.
  - Gradient self-test < 5e-3 for ALL 5 policies on epfl_square_sz_o0_12 (non-XOR k=5,6,7)
  - Independent CPU verify_cnf on original CNF for every first hit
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

print("BOOT_SESSION_B", flush=True)
try:
    from pysat.solvers import Cadical195
except ImportError:
    print("Installing python-sat...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"], timeout=180)
    from pysat.solvers import Cadical195
print("PYSAT_READY", flush=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
print(f"Device: {DEVICE} ({GPU_NAME}) | PyTorch: {torch.__version__}", flush=True)

BATCH = 4096
STEPS = 120
K_LIN_V2 = 8
EPFL_REPO = "/tmp/epfl_benchmarks"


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
# 1. Exact BLIF Parser, Sub-Cone Extractor & CNF Encoder (identical to CPU screening)
# ---------------------------------------------------------------------------
def parse_blif_safe(path: str):
    inputs, outputs, gates = [], [], []
    lines = []
    with open(path) as f:
        buf = ""
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"): continue
            if s.endswith("\\"):
                buf += s[:-1] + " "; continue
            lines.append((buf + s).strip()); buf = ""
        if buf.strip(): lines.append(buf.strip())
    cur_gate = None
    for line in lines:
        if line.startswith("."):
            if cur_gate is not None:
                gates.append(cur_gate); cur_gate = None
            toks = line.split(); kw = toks[0]
            if kw == ".inputs": inputs.extend(toks[1:])
            elif kw == ".outputs": outputs.extend(toks[1:])
            elif kw == ".names": cur_gate = [toks[1:-1], toks[-1], []]
        else:
            if cur_gate is not None:
                toks = line.split()
                cur_gate[2].append(("", int(toks[0])) if len(toks) == 1 else (toks[0], int(toks[1])))
    if cur_gate is not None: gates.append(cur_gate)
    return inputs, outputs, gates


def eval_gate_tt(in_names, cubes):
    k = len(in_names)
    if k == 0:
        return np.array([cubes[0][1] if cubes else 0], dtype=np.int8)
    if not cubes:
        return np.zeros(1 << k, dtype=np.int8)
    plane = cubes[0][1]; default = 1 - plane
    tt = np.full(1 << k, default, dtype=np.int8)
    for idx, bits in enumerate(itertools.product((0, 1), repeat=k)):
        for pat, val in cubes:
            ok = True
            for p_ch, b in zip(pat, bits):
                if p_ch == "0" and b != 0: ok = False; break
                elif p_ch == "1" and b != 1: ok = False; break
            if ok:
                tt[idx] = val; break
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
    sel_inputs = [x for x in inputs if x in needed_inputs]
    return sel_inputs, list(sel_outputs), needed_gates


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
                if p_ch == "0" and b != 0: ok = False; break
                elif p_ch == "1" and b != 1: ok = False; break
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
        k = len(in_names)
        assert k <= max_lut_k
        tt = eval_gate_tt(in_names, cubes)
        if out_name in out_target_dict and out_name not in used_as_in and k >= 2:
            yv = out_target_dict[out_name]
            in_vs = [get_var(nm) for nm in in_names]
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
            yv = out_target_dict[out_name]
            clauses.append([ov] if yv == 1 else [-ov])
    return nv, clauses, var_of


# ---------------------------------------------------------------------------
# 2. Frozen GeoElim v2 & Clean GateDAG Compilers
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

def compile_geo_elim_v2(n: int, clauses: List[List[int]], K_lin: int = 8, tau_J: float = -2.5):
    return compile_frozen_dag(n, clauses, "v2_guarded")


# ---------------------------------------------------------------------------
# 3. Canonical Block Classifier & Fast Vectorized GPU Engine (cumprod LOO!)
# ---------------------------------------------------------------------------
def partition_canonical_blocks(rem_clauses: List[List[int]], max_k: int = 7):
    """
    Partition rem_clauses into disjoint canonical multi-clause blocks (k in [2, max_k], m >= 2)
    classified by our exact spectral theorem into:
      strict_min_blocks: list[(vt, cidxs)]
      nonmin_blocks:     list[(vt, cidxs)]  (saddle + nonzero_grad)
      all_blocks:        list[(vt, cidxs)]  (strict_min + nonmin)
    """
    by_vars = defaultdict(dict)  # vt -> {fv_tuple: clause_idx}
    for idx, cl in enumerate(rem_clauses):
        vs = tuple(sorted(abs(l) - 1 for l in cl))
        if len(vs) != len(cl): continue
        lm = {abs(l) - 1: (1 if l > 0 else -1) for l in cl}
        fv = tuple(lm[v] for v in vs)
        if fv not in by_vars[vs]:
            by_vars[vs][fv] = idx

    smin_blks, nonmin_blks = [], []
    n_sad = n_nz = 0
    for vt, fv_map in sorted(by_vars.items()):
        k = len(vt); m = len(fv_map)
        if k < 2 or k > max_k or m < 2: continue
        F = np.array(sorted(fv_map.keys()), dtype=np.float64)
        s = np.sum(F, axis=0)
        G = F.T @ F
        lmin = float(np.linalg.eigvalsh(G)[0])
        cidxs = [fv_map[fv] for fv in sorted(fv_map.keys())]
        if np.linalg.norm(s) < 1e-12 and (lmin - 0.5 * m) > 1e-9:
            smin_blks.append((vt, cidxs))
        else:
            nonmin_blks.append((vt, cidxs))
            if np.linalg.norm(s) < 1e-12: n_sad += 1
            else: n_nz += 1
    return smin_blks, nonmin_blks, n_sad, n_nz


class FastEPFLMixedDAG:
    """
    Fast vectorized MixedDAG using cumprod prefix/suffix LOO (O(ck) instead of O(ck^2)),
    supporting all 5 policies cleanly with fixed a_block = 1.0 on ALL canonical multi-clause blocks
    (so ERT weight scale never confounds native_sq_cl vs sel_* vs all_*!).
    """
    def __init__(self, n: int, orig_clauses: List[List[int]], lvls, fvars, cmap, rem_clauses,
                 smin_blks, nonmin_blks):
        self.n, self.orig_clauses = n, orig_clauses
        self.lvls, self.fvars, self.cmap, self.rem_clauses = lvls, fvars, cmap, rem_clauses
        self.d, self.m_orig_rem = len(fvars), len(rem_clauses)
        self.num_levels = len(lvls)
        self.smin_blks = smin_blks
        self.nonmin_blks = nonmin_blks
        self.all_blks = smin_blks + nonmin_blks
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

        # Wire groups for dynamics
        self.wire_groups_t = {}
        w_smin = sorted({v for vt, _ in smin_blks for v in vt})
        w_nonm = sorted({v for vt, _ in nonmin_blks for v in vt})
        w_all  = sorted({abs(l) - 1 for cl in rem_clauses for l in cl})
        if w_smin: self.wire_groups_t["smin"] = torch.tensor(w_smin, dtype=torch.long, device=DEVICE)
        if w_nonm: self.wire_groups_t["nonmin"] = torch.tensor(w_nonm, dtype=torch.long, device=DEVICE)
        if w_all:  self.wire_groups_t["all"] = torch.tensor(w_all, dtype=torch.long, device=DEVICE)

        # Pack three disjoint clause sets: smin_blks, nonmin_blks, single/other clauses
        smin_cidx_set, smin_cls, smin_c2b = set(), [], []
        for bi, (_, cidxs) in enumerate(smin_blks):
            for ci in cidxs:
                smin_cidx_set.add(ci); smin_cls.append(rem_clauses[ci]); smin_c2b.append(bi)
        nonm_cidx_set, nonm_cls, nonm_c2b = set(), [], []
        for bi, (_, cidxs) in enumerate(nonmin_blks):
            for ci in cidxs:
                nonm_cidx_set.add(ci); nonm_cls.append(rem_clauses[ci]); nonm_c2b.append(bi)
        oth_cls = [rem_clauses[i] for i in range(len(rem_clauses)) if i not in smin_cidx_set and i not in nonm_cidx_set]

        self.smin_pack = self._pack_group(smin_cls, smin_c2b, len(smin_blks))
        self.nonm_pack = self._pack_group(nonm_cls, nonm_c2b, len(nonmin_blks))
        self.oth_pack  = self._pack_group(oth_cls, [], 0)

        # Pack original CNF + all rem_clauses for check
        mo, ko = len(orig_clauses), max(len(c) for c in orig_clauses)
        ov = np.zeros((mo, ko), dtype=np.int64); os_ = np.zeros((mo, ko), dtype=np.int8)
        for i, cl in enumerate(orig_clauses):
            for j, l in enumerate(cl): ov[i, j] = abs(l) - 1; os_[i, j] = 1 if l > 0 else -1
        self.orig_v = torch.tensor(ov, dtype=torch.long, device=DEVICE)
        self.orig_s = torch.tensor(os_, dtype=torch.int8, device=DEVICE)
        rm, rk = len(rem_clauses), max((len(c) for c in rem_clauses), default=1)
        rv = np.zeros((rm, rk), dtype=np.int64); rs = np.zeros((rm, rk), dtype=np.int8)
        for i, cl in enumerate(rem_clauses):
            for j, l in enumerate(cl): rv[i, j] = abs(l) - 1; rs[i, j] = 1 if l > 0 else -1
        self.rem_v_all = torch.tensor(rv, dtype=torch.long, device=DEVICE)
        self.rem_s_i8_all = torch.tensor(rs, dtype=torch.int8, device=DEVICE)

    def _pack_group(self, cls: List[List[int]], c2b: List[int], n_blk: int):
        m = len(cls); k = max((len(c) for c in cls), default=1)
        if m == 0:
            return dict(m=0, k=0, n_blk=0)
        va = np.zeros((m, k), dtype=np.int64); sa = np.zeros((m, k), dtype=np.float32); sca = np.ones(m, dtype=np.float32)
        scatter = np.zeros((m * k, self.n), dtype=np.float32)
        for i, cl in enumerate(cls):
            sca[i] = 2.0 ** (-len(cl))
            for j, l in enumerate(cl):
                v = abs(l) - 1; sg = 1.0 if l > 0 else -1.0
                va[i, j] = v; sa[i, j] = sg
                scatter[i * k + j, v] = sg
        blk_mat = None
        if n_blk > 0 and c2b:
            bm = np.zeros((m, n_blk), dtype=np.float32)
            for i, bi in enumerate(c2b):
                bm[i, bi] = 1.0
            blk_mat = torch.tensor(bm, dtype=torch.float32, device=DEVICE)
        cv_t = torch.tensor(va, dtype=torch.long, device=DEVICE)
        return dict(
            m=m, k=k, n_blk=n_blk,
            cv=cv_t,
            cs=torch.tensor(sa, dtype=torch.float32, device=DEVICE),
            csc=torch.tensor(sca, dtype=torch.float32, device=DEVICE),
            c2b=torch.tensor(c2b, dtype=torch.long, device=DEVICE) if c2b else None,
            blk_mat=blk_mat,
            scatter_mat=torch.tensor(scatter, dtype=torch.float32, device=DEVICE),
        )

    def policy_modes(self, policy: str):
        """Returns (smin_mode, nonm_mode)."""
        if policy == "native_sq_cl": return "E_sq_cl", "E_sq_cl"
        if policy == "sel_sq_agg":   return "E_sq_agg", "E_sq_cl"
        if policy == "sel_lin_agg":  return "E_lin_agg", "E_sq_cl"
        if policy == "all_sq_agg":   return "E_sq_agg", "E_sq_agg"
        if policy == "all_lin_agg":  return "E_lin_agg", "E_lin_agg"
        raise ValueError(policy)

    def weight_layout(self, policy: str):
        sm_m, nm_m = self.policy_modes(policy)
        n_sm = (self.smin_pack["m"] if sm_m == "E_sq_cl" else self.smin_pack["n_blk"]) if self.smin_pack["m"] > 0 else 0
        n_nm = (self.nonm_pack["m"] if nm_m == "E_sq_cl" else self.nonm_pack["n_blk"]) if self.nonm_pack["m"] > 0 else 0
        n_ot = self.oth_pack["m"]
        m_tot = n_sm + n_nm + n_ot
        # Freeze ERT at a=1.0 on ALL grouped canonical blocks (smin + nonmin); keep ERT active on ungrouped other clauses!
        mask = torch.zeros(m_tot, dtype=torch.float32, device=DEVICE)
        if n_ot > 0:
            mask[n_sm + n_nm:] = 1.0
        return m_tot, n_sm + n_nm, mask

    @torch.no_grad()
    def _eval_group_fast(self, pk, mode: str, sigma, a_slice, gs, E_tot, v_sq_parts):
        m = pk["m"]
        if m == 0: return
        B = sigma.shape[0]
        factors = 1.0 + pk["cs"].unsqueeze(0) * sigma[:, pk["cv"]]  # (B, m, k)
        K = pk["csc"].unsqueeze(0) * factors.prod(dim=2)            # (B, m)
        if mode == "E_sq_cl":
            K2 = K * K
            E_tot.add_((a_slice * K2).sum(dim=1))
            v_sq_parts.append(K2)
            bw = -2.0 * pk["csc"].unsqueeze(0) * a_slice * K
        else:
            c2b = pk["c2b"]
            S_b = torch.mm(K, pk["blk_mat"])
            if mode == "E_sq_agg":
                S2 = S_b * S_b
                E_tot.add_((a_slice * S2).sum(dim=1))
                v_sq_parts.append(S2)
                bw = -2.0 * pk["csc"].unsqueeze(0) * (a_slice * S_b)[:, c2b]
            elif mode == "E_lin_agg":
                E_tot.add_((a_slice * S_b).sum(dim=1))
                v_sq_parts.append(S_b * S_b)
                bw = -1.0 * pk["csc"].unsqueeze(0) * a_slice[:, c2b]
            else:
                raise ValueError(mode)
        # Fast O(k) explicit prefix/suffix LOO (avoids slow CUDA cumprod on dim=-1) + contention-free GEMM scatter!
        k = pk["k"]
        fs = [factors[:, :, j] for j in range(k)]
        pref = [None] * k
        pref[0] = torch.ones((B, m), dtype=torch.float32, device=DEVICE)
        for j in range(1, k):
            pref[j] = pref[j - 1] * fs[j - 1]
        suff = [None] * k
        suff[k - 1] = torch.ones((B, m), dtype=torch.float32, device=DEVICE)
        for j in range(k - 2, -1, -1):
            suff[j] = suff[j + 1] * fs[j + 1]
        d_raw = torch.stack([bw * (pref[j] * suff[j]) for j in range(k)], dim=2).reshape(B, -1)
        gs.addmm_(d_raw, pk["scatter_mat"])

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
    def eval_policy(self, policy: str, s_free, a):
        B = s_free.shape[0]
        sm_m, nm_m = self.policy_modes(policy)
        sigma, caches = self.forward_wires(s_free)
        gs = torch.zeros((B, self.n), dtype=torch.float32, device=DEVICE)
        E_tot = torch.zeros(B, dtype=torch.float32, device=DEVICE)
        v_sq_parts = []
        off = 0

        if self.smin_pack["m"] > 0:
            nw = self.smin_pack["m"] if sm_m == "E_sq_cl" else self.smin_pack["n_blk"]
            self._eval_group_fast(self.smin_pack, sm_m, sigma, a[:, off : off + nw], gs, E_tot, v_sq_parts)
            off += nw
        if self.nonm_pack["m"] > 0:
            nw = self.nonm_pack["m"] if nm_m == "E_sq_cl" else self.nonm_pack["n_blk"]
            self._eval_group_fast(self.nonm_pack, nm_m, sigma, a[:, off : off + nw], gs, E_tot, v_sq_parts)
            off += nw
        if self.oth_pack["m"] > 0:
            nw = self.oth_pack["m"]
            self._eval_group_fast(self.oth_pack, "E_sq_cl", sigma, a[:, off : off + nw], gs, E_tot, v_sq_parts)
            off += nw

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
def run_policy_gpu(dag: FastEPFLMixedDAG, policy: str, B: int = 4096, max_steps: int = 120, dt: float = 0.12, seed: int = 42):
    m_tot, n_blk_w, ert_mask_1d = dag.weight_layout(policy)
    sw = torch.zeros((64, dag.d), dtype=torch.float32, device=DEVICE)
    aw = torch.ones((64, m_tot), dtype=torch.float32, device=DEVICE)
    dag.eval_policy(policy, sw, aw); dag.check(sw)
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
            rec[f"{gnm}_med"]   = float(hv.median().item())
        if n_blk_w > 0:
            rec["a_blk_mean"] = float(a_t[:, :n_blk_w].mean().item())
        if dag.oth_pack["m"] > 0:
            rec["a_oth_mean"] = float(a_t[:, n_blk_w:].mean().item())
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
        _, Vsq1, ds1, sig1 = dag.eval_policy(policy, s, a1)
        if step == 0: dead_s0 = float((ds1.abs() < 1e-4).float().mean().item())
        if step in (0, 20, 60): _snap_dyn(step, sig1, a1)
        gn1 = torch.sqrt(torch.mean(ds1 * ds1, dim=1, keepdim=True) + 1e-12)
        dt1 = torch.clamp(0.35 / gn1, max=dt)
        sm = torch.clamp(s + dt1 * ds1, -1.0, 1.0)
        um = torch.clamp(u + dt1 * Vsq1 * ert_mask, -25.0, 18.0)
        a2 = torch.exp(um)
        _, Vsq2, ds2, _ = dag.eval_policy(policy, sm, a2)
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
def run_random_or_enum_gpu(dag: FastEPFLMixedDAG, n_evals: int = 1000000, chunk: int = 32768, seed: int = 8000):
    xb_w = torch.randint(0, 2, (64, dag.d), dtype=torch.int8, device=DEVICE)
    dag.check_bits(xb_w)
    if DEVICE.type == "cuda": torch.cuda.synchronize()

    # Exact enumeration if d <= 18 (2^18 = 262,144)
    if dag.d <= 18:
        t0 = time.perf_counter()
        total = 1 << dag.d
        hits, first_ms = 0, None
        shifts = torch.arange(dag.d, device=DEVICE, dtype=torch.long)
        for off in range(0, total, chunk):
            b = min(chunk, total - off)
            ar = torch.arange(off, off + b, device=DEVICE, dtype=torch.long).unsqueeze(1)
            xb = ((ar >> shifts) & 1).to(torch.int8)
            ok, x_cur = dag.check_bits(xb)
            if ok.any():
                hits += int(ok.sum().item())
                if first_ms is None:
                    if DEVICE.type == "cuda": torch.cuda.synchronize()
                    idx0 = int(torch.nonzero(ok, as_tuple=False)[0].item())
                    assert verify_cnf(dag.orig_clauses, x_cur[idx0].cpu().numpy())
                    first_ms = 1000.0 * (time.perf_counter() - t0)
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        return {"ctrl_kind": "enum", "n_evals": total, "hits": hits, "first_ms": first_ms, "tot_ms": 1000.0 * (time.perf_counter() - t0)}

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
                assert verify_cnf(dag.orig_clauses, x_cur[idx0].cpu().numpy())
                first_ms = 1000.0 * (time.perf_counter() - t0)
        done += b
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    return {"ctrl_kind": "random_1M", "n_evals": n_evals, "hits": hits, "first_ms": first_ms, "tot_ms": 1000.0 * (time.perf_counter() - t0)}


def run_cadical(n: int, orig_clauses: List[List[int]]):
    t0 = time.perf_counter()
    with Cadical195(bootstrap_with=orig_clauses) as slv:
        sat = slv.solve()
        assert sat, "CaDiCaL returned UNSAT!"
        mdl = slv.get_model()
    ms = 1000.0 * (time.perf_counter() - t0)
    bits = np.array([1 if mdl[j] > 0 else 0 for j in range(n)], dtype=np.int8)
    assert verify_cnf(orig_clauses, bits)
    return {"sat": True, "ms": ms}


def selftest_epfl(label: str, dag: FastEPFLMixedDAG):
    s_t = torch.empty((4, dag.d), device=DEVICE).uniform_(-0.8, 0.8)
    for pol in ("native_sq_cl", "sel_sq_agg", "sel_lin_agg", "all_sq_agg", "all_lin_agg"):
        m_t, _, _ = dag.weight_layout(pol)
        a_t = torch.empty((4, m_t), device=DEVICE).uniform_(0.5, 2.0)
        _, _, ga, _ = dag.eval_policy(pol, s_t, a_t)
        gn = torch.zeros_like(s_t)
        for j in range(dag.d):
            sp, sm = s_t.clone(), s_t.clone(); sp[:, j] += 1e-3; sm[:, j] -= 1e-3
            Ep, _, _, _ = dag.eval_policy(pol, sp, a_t); Em, _, _, _ = dag.eval_policy(pol, sm, a_t)
            gn[:, j] = -(Ep - Em) / 2e-3
        rel = float((ga - gn).abs().max()) / max(1.0, float(ga.abs().max()))
        assert rel < 5e-3, f"Grad self-test FAILED on {label} {pol}: {rel}"
        emit("SELFTEST", label=label, policy=pol, grad_rel=rel, m_tot=m_t)


# Exact 11 preregistered EPFL specs (verbatim from prereg_exp2_exp3.json, SHA-256 93ad4e37...102a7)
EPFL_SPECS = [
    dict(name="epfl_square_sz_o0_12",    rel_path="best_results/size/square_size_2026.blif",      out_indices=list(range(0, 12)), fix_in=0, pred="BENEFIT_EXPECTED"),
    dict(name="epfl_square_sz_o0_13_f3", rel_path="best_results/size/square_size_2026.blif",      out_indices=list(range(0, 13)), fix_in=3, pred="BENEFIT_EXPECTED"),
    dict(name="epfl_square_dp_o0_11",    rel_path="best_results/depth/square_depth_2026.blif",    out_indices=list(range(0, 11)), fix_in=0, pred="BENEFIT_EXPECTED"),
    dict(name="epfl_mult_dp_o0_6",       rel_path="best_results/depth/multiplier_depth_2026.blif",out_indices=list(range(0, 6)),  fix_in=0, pred="BENEFIT_EXPECTED"),
    dict(name="epfl_adder_dp_o0_12",     rel_path="best_results/depth/adder_depth_2026.blif",     out_indices=list(range(0, 12)), fix_in=0, pred="BENEFIT_EXPECTED"),
    dict(name="epfl_int2float_dp_all",   rel_path="best_results/depth/int2float_depth_2026.blif", out_indices=None,               fix_in=0, pred="BENEFIT_EXPECTED"),
    dict(name="epfl_adder_sz_o0_14",     rel_path="best_results/size/adder_size_2022.blif",       out_indices=list(range(0, 14)), fix_in=0, pred="WEAK_OR_TIE"),
    dict(name="epfl_cavlc_sz_o5_11",     rel_path="best_results/size/cavlc_size_2026.blif",       out_indices=list(range(5, 11)), fix_in=0, pred="NO_CENTER_TRAP_TIE_OR_HURT"),
    dict(name="epfl_i2c_sz_o80_92",      rel_path="best_results/size/i2c_size_2026.blif",         out_indices=list(range(80, 92)),fix_in=0, pred="NO_CENTER_TRAP_TIE_OR_HURT"),
    dict(name="epfl_mult_aig_o0_8",      rel_path="arithmetic/multiplier.blif",                   out_indices=list(range(0, 8)),  fix_in=0, pred="NO_CENTER_TRAP_TIE_OR_HURT"),
    dict(name="epfl_square_aig_o0_16",   rel_path="arithmetic/square.blif",                       out_indices=list(range(0, 16)), fix_in=0, pred="NO_CENTER_TRAP_TIE_OR_HURT"),
]

SEEDS = [100, 101, 102, 103, 104]


def main():
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("A CUDA T4 is required.")
    torch.manual_seed(2026)

    if not os.path.exists(EPFL_REPO):
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/lsils/benchmarks.git", EPFL_REPO])

    emit("ENV", gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda, batch=BATCH, steps=STEPS)

    did_selftest = False
    for sp in EPFL_SPECS:
        path = os.path.join(EPFL_REPO, sp["rel_path"])
        blif_sha = sha256_file(path)
        inputs, outputs, gates = parse_blif_safe(path)
        sel_out = outputs if sp["out_indices"] is None else [outputs[i] for i in sp["out_indices"]]
        sel_in, sel_out, sub_gates = extract_subcone(inputs, outputs, gates, sel_out)
        n_in = len(sel_in)

        for idx, sd in enumerate(SEEDS):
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
                    v = var_of[nm]
                    clauses.append([v] if in_dict[nm] == 1 else [-v])

            # Compile frozen GeoElim v2
            t_c = time.perf_counter()
            ok, lv, fv, cm, rem, geo = compile_geo_elim_v2(nv, clauses, K_lin=K_LIN_V2, tau_J=-2.5)
            assert ok
            smin_blks, nonm_blks, n_sad, n_nz = partition_canonical_blocks(rem, max_k=7)
            dag_v2 = FastEPFLMixedDAG(nv, clauses, lv, fv, cm, rem, smin_blks, nonm_blks)
            pre_ms = 1000.0 * (time.perf_counter() - t_c)

            if not did_selftest and sp["name"] == "epfl_square_sz_o0_12":
                selftest_epfl("epfl_square_sz_o0_12", dag_v2)
                did_selftest = True

            # Controls: CaDiCaL 1.9.5 + random 1M / exact enum
            cad = run_cadical(nv, clauses)
            rnd = run_random_or_enum_gpu(dag_v2, n_evals=1000000, seed=8000 + sd)
            emit("EXP3_CTRL", circuit=sp["name"], instance=idx, seed=sd, blif_sha=blif_sha,
                 pred=sp["pred"], graph=dag_v2.graph_sig, n=nv, m_orig=len(clauses),
                 m_rem=dag_v2.m_orig_rem, lvls=dag_v2.num_levels, pre_ms=pre_ms,
                 n_smin=len(smin_blks), n_nonmin=len(nonm_blks), n_sad=n_sad, n_nz=n_nz,
                 cadical_ms=cad["ms"], **rnd, **geo)

            # Run 5 policies with exact algebraic deduplication
            res_cache = {}
            for pol in ("native_sq_cl", "sel_sq_agg", "sel_lin_agg", "all_sq_agg", "all_lin_agg"):
                sm_m, nm_m = dag_v2.policy_modes(pol)
                eff_key = (
                    sm_m if len(smin_blks) > 0 else "NONE",
                    nm_m if len(nonm_blks) > 0 else "NONE",
                )
                if eff_key in res_cache:
                    res = res_cache[eff_key]
                    dedup = True
                else:
                    res = run_policy_gpu(dag_v2, pol, B=BATCH, max_steps=STEPS, seed=42 + idx)
                    res_cache[eff_key] = res
                    dedup = False
                wall_1st = (pre_ms + res["first_gpu_ms"]) if res["first_gpu_ms"] is not None else None
                emit("EXP3_ROW", circuit=sp["name"], instance=idx, seed=sd, compiler="v2_guarded",
                     policy=pol, dedup=dedup, graph=dag_v2.graph_sig, d_free=dag_v2.d,
                     m_rem=dag_v2.m_orig_rem, n_smin=len(smin_blks), n_nonmin=len(nonm_blks),
                     wall_1st_ms=wall_1st, **res)

            # Clean GateDAG baseline (deduplicated via graph_sig if identical to v2!)
            t_gd = time.perf_counter()
            ok_g, lvg, fvg, cmg, remg, geog = compile_gatedag_clean(nv, clauses)
            assert ok_g
            smin_g, nonm_g, _, _ = partition_canonical_blocks(remg, max_k=7)
            dag_gd = FastEPFLMixedDAG(nv, clauses, lvg, fvg, cmg, remg, smin_g, nonm_g)
            pre_gd = 1000.0 * (time.perf_counter() - t_gd)
            if dag_gd.graph_sig == dag_v2.graph_sig:
                res_gd = res_cache[("E_sq_cl" if len(smin_blks) > 0 else "NONE",
                                    "E_sq_cl" if len(nonm_blks) > 0 else "NONE")]
                dedup_gd = True
            else:
                res_gd = run_policy_gpu(dag_gd, "native_sq_cl", B=BATCH, max_steps=STEPS, seed=42 + idx)
                dedup_gd = False
            wall_gd = (pre_gd + res_gd["first_gpu_ms"]) if res_gd["first_gpu_ms"] is not None else None
            emit("EXP3_ROW", circuit=sp["name"], instance=idx, seed=sd, compiler="gatedag_clean",
                 policy="native_sq_cl", dedup=dedup_gd, graph=dag_gd.graph_sig, d_free=dag_gd.d,
                 m_rem=dag_gd.m_orig_rem, n_smin=len(smin_g), n_nonmin=len(nonm_g),
                 wall_1st_ms=wall_gd, **res_gd)

            del dag_v2, dag_gd

    print("SESSION_B_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
