"""
GeoElim v2 — Clean Geometry-Preserving Bidirectional Variable Elimination.

Created as a separate file (`geo_elim_v2.py`), leaving `geo_elim.py` (v1) completely untouched.

Two surgical fixes motivated strictly by Phase 3A + 3B ablations:
  1. Fix Stage-2 leakage bug (from geo_elim.py L486-502):
       In v1, Stage 2 swept all unconsumed original `xor_eqs` — unintentionally re-absorbing
       XOR rows that Stage 1 explicitly rejected due to `K_lin`, stacking them into deep
       multi-level XOR chains (`lvls = 3..5` on Mixed-80, `formal_expr_deg = 81k` on SPECK-R3).
       In v2, Stage 2 ONLY eliminates non-linear functional gates (`AND` / `MAJ`), strictly
       respecting Stage 1's `K_lin` linear fill-in boundary!
  2. Explicit `K_lin` parameter (selected via CPU-only static dry-run across {4, 8, 12},
     separating computational fill-in control from Step-2 Jacobian guarding).
"""

from __future__ import annotations
import math, time
from collections import defaultdict
from typing import List, Tuple, Dict, Set, Optional
import numpy as np


class MixedNode:
    def __init__(
        self,
        kind: str,
        out: int,
        inputs: List[int],
        input_signs: List[float],
        const_sign: float = 1.0,
    ):
        self.kind = kind
        self.out = out
        self.inputs = inputs
        self.input_signs = input_signs
        self.const_sign = const_sign


class CompileTimeoutError(Exception):
    pass


def _unit_propagate_raw(n: int, clauses: List[List[int]]) -> Tuple[bool, Dict[int, int], List[List[int]]]:
    fixed: Dict[int, int] = {}
    cur = [list(c) for c in clauses]
    while True:
        changed = False
        nxt = []
        for cl in cur:
            sat, rem = False, []
            for l in cl:
                v = abs(l) - 1
                if v in fixed:
                    if (l > 0 and fixed[v] == 1) or (l < 0 and fixed[v] == 0):
                        sat = True; break
                else:
                    rem.append(l)
            if sat: continue
            if not rem: return False, {}, []
            if len(rem) == 1:
                u = rem[0]; uv = abs(u) - 1; uval = 1 if u > 0 else 0
                if uv in fixed and fixed[uv] != uval: return False, {}, []
                fixed[uv] = uval; changed = True
            else:
                nxt.append(rem)
        cur = nxt
        if not changed: break
    return True, fixed, cur


def extract_all_structures(n: int, clauses: List[List[int]], max_xor_len: int = 4):
    ok, fixed, cur = _unit_propagate_raw(n, clauses)
    if not ok:
        return False, {}, [], [], []
    uq_sets: List[frozenset] = []
    seen = set()
    for cl in cur:
        ls = sorted(set(cl), key=lambda l: (abs(l), l))
        if len({abs(l) for l in ls}) != len(ls): continue
        fs = frozenset(ls)
        if fs not in seen:
            seen.add(fs); uq_sets.append(fs)
    ci_map = {fs: i for i, fs in enumerate(uq_sets)}
    uq_clauses = [list(fs) for fs in uq_sets]

    by_vars: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    pos_pairs = defaultdict(list)
    for i, fs in enumerate(uq_sets):
        by_vars[tuple(sorted(abs(l) - 1 for l in fs))].append(i)
        if len(fs) == 3:
            ls = list(fs)
            for j in range(3):
                r = sorted([ls[k] for k in range(3) if k != j])
                pos_pairs[ls[j]].append((r[0], r[1], i))

    nl_gates: List[Tuple[MixedNode, Set[int]]] = []
    seen_nl_out: Set[int] = set()
    for i, fs in enumerate(uq_sets):
        if len(fs) != 3: continue
        ls = list(fs)
        for pi in range(3):
            ol = ls[pi]
            if ol < 0 or (ol - 1) in seen_nl_out: continue
            ot = [ls[j] for j in range(3) if j != pi]
            la, lb = -ot[0], -ot[1]
            c1, c2 = frozenset([-ol, la]), frozenset([-ol, lb])
            if c1 in ci_map and c2 in ci_map:
                node = MixedNode("AND", ol - 1, [abs(la) - 1, abs(lb) - 1], [1.0 if la > 0 else -1.0, 1.0 if lb > 0 else -1.0])
                nl_gates.append((node, {i, ci_map[c1], ci_map[c2]}))
                seen_nl_out.add(ol - 1); break

    for ov in range(n):
        if ov in seen_nl_out: continue
        op, on = ov + 1, -(ov + 1)
        npairs = pos_pairs.get(on, [])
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
                        node = MixedNode("MAJ", ov, [abs(la) - 1, abs(lb) - 1, abs(lc) - 1],
                                         [1.0 if la > 0 else -1.0, 1.0 if lb > 0 else -1.0, 1.0 if lc > 0 else -1.0])
                        nl_gates.append((node, {ci_map[r] for r in req}))
                        seen_nl_out.add(ov); found = True; break
                if found: break

    xor_eqs: List[Tuple[List[int], int, Set[int]]] = []
    for vt, idxs in by_vars.items():
        k = len(vt)
        if k < 2 or k > max_xor_len: continue
        needed = 1 << (k - 1)
        if len(idxs) < needed: continue
        forb = {0: [], 1: []}
        for i in idxs:
            lm = {abs(l) - 1: (0 if l > 0 else 1) for l in uq_sets[i]}
            bits = tuple(lm[v] for v in vt)
            forb[sum(bits) % 2].append((i, bits))
        for bp in (0, 1):
            ent = forb[bp]
            if len({b for _, b in ent}) == needed:
                xor_eqs.append((list(vt), 1 - bp, {i for i, _ in ent}))

    return True, fixed, nl_gates, xor_eqs, uq_clauses


def _toposort_nodes(nodes: List[MixedNode]) -> Optional[List[List[MixedNode]]]:
    by_out = {g.out: g for g in nodes}
    state: Dict[int, int] = {}
    lvl_of: Dict[int, int] = {}

    def dfs(v: int) -> int:
        if v not in by_out: return 0
        st = state.get(v, 0)
        if st == 1: return -1
        if st == 2: return lvl_of[v]
        state[v] = 1
        mx = 0
        for iv in by_out[v].inputs:
            r = dfs(iv)
            if r < 0: return -1
            if r > mx: mx = r
        state[v] = 2
        lvl_of[v] = mx + 1
        return mx + 1

    max_l = 0
    for g in nodes:
        r = dfs(g.out)
        if r < 0: return None
        if r > max_l: max_l = r
    levels: List[List[MixedNode]] = [[] for _ in range(max_l)]
    for g in nodes:
        levels[lvl_of[g.out] - 1].append(g)
    return levels


def evaluate_mixed_dag_geometry(
    n: int,
    levels: List[List[MixedNode]],
    free_vars: List[int],
    const_map: Dict[int, int],
    rem_clauses: List[List[int]],
) -> Dict[str, float]:
    d = len(free_vars)
    if d == 0 or not rem_clauses:
        return {"d_free": float(d), "log10_J_min": 0.0, "log10_J_p5": 0.0, "static_dead_frac": 0.0}
    nu0 = (0.85 ** 2) / 3.0
    var_e = np.full(n, 1.0, dtype=np.float64)
    J2 = np.zeros((n, d), dtype=np.float64)
    for j, v in enumerate(free_vars):
        var_e[v] = nu0; J2[v, j] = 1.0
    for lv in levels:
        for g in lv:
            if g.kind == "AND":
                a, b = g.inputs; va, vb = var_e[a], var_e[b]
                var_e[g.out] = 0.25 * (1.0 + va + vb + va * vb)
                J2[g.out] = (0.25 * (1.0 + vb)) * J2[a] + (0.25 * (1.0 + va)) * J2[b]
            elif g.kind == "MAJ":
                a, b, c = g.inputs; va, vb, vc = var_e[a], var_e[b], var_e[c]
                var_e[g.out] = 0.25 * (va + vb + vc + va * vb * vc)
                J2[g.out] = (
                    (0.25 * (1.0 + vb * vc)) * J2[a]
                    + (0.25 * (1.0 + va * vc)) * J2[b]
                    + (0.25 * (1.0 + va * vb)) * J2[c]
                )
            elif g.kind == "XOR":
                ivs = g.inputs; vs = [var_e[iv] for iv in ivs]
                var_e[g.out] = float(np.prod(vs)) if vs else 1.0
                acc = np.zeros(d, dtype=np.float64)
                for p, iv in enumerate(ivs):
                    g2 = 1.0
                    for q, vv in enumerate(vs):
                        if q != p: g2 *= vv
                    acc += g2 * J2[iv]
                J2[g.out] = acc
    gv2 = np.zeros(d, dtype=np.float64)
    for cl in rem_clauses:
        sc = 2.0 ** (-len(cl))
        w = (2.0 * sc * sc) ** 2
        for l in cl: gv2 += w * J2[abs(l) - 1]
    J_rms = np.sqrt(np.maximum(gv2, 1e-30))
    logJ = np.log10(np.maximum(J_rms, 1e-15))
    return {
        "d_free": float(d),
        "log10_J_min": float(np.min(logJ)),
        "log10_J_p5": float(np.percentile(logJ, 5)),
        "static_dead_frac": float(np.mean(J_rms < 1e-3)),
    }


def run_geo_elim_v2(
    n: int,
    clauses: List[List[int]],
    K_lin: float = 8,
    use_guard: bool = True,
    tau_J: float = -2.5,
    deadline: Optional[float] = None,
):
    """
    GeoElim v2:
      Stage 1: Bidirectional GF(2) bounded by `K_lin`, prioritizing non-NL-gate outputs.
      Stage 2: Non-linear gate elimination (`AND` / `MAJ` ONLY — never re-absorbing
               XOR equations rejected by Stage 1's `K_lin`!), optionally guarded by
               `log10_J_min >= tau_J` and `static_dead_frac == 0.0`.
    """
    ok, fixed, nl_gates, xor_eqs, uq_clauses = extract_all_structures(n, clauses, max_xor_len=4)
    if not ok:
        return False, [], [], {}, [], {}, {}
    vm_all = (1 << n) - 1
    nl_out_set = {g.out for g, _ in nl_gates}

    orig_xm = []
    for vs, rhs, cis in xor_eqs:
        m = (rhs & 1) << n
        for v in vs: m ^= (1 << v)
        orig_xm.append((m, cis))
    pivots = [(v, (val << n) | (1 << v)) for v, val in fixed.items()]
    rows = [m for m, _ in orig_xm if m != 0]

    while rows:
        if deadline is not None and time.perf_counter() > deadline:
            raise CompileTimeoutError("stage1")
        clean = []
        for r in rows:
            if r == 0: continue
            if (r & vm_all) == 0: return False, [], [], {}, [], {}, {}
            clean.append(r)
        rows = clean
        if not rows: break
        rows.sort(key=lambda r: bin(r & vm_all).count("1"))
        chosen = None
        for r_idx, cr in enumerate(rows):
            if bin(cr & vm_all).count("1") - 1 > K_lin: break
            vm = cr & vm_all
            cv = [v for v in range(n) if (vm >> v) & 1]
            cv.sort(key=lambda v: (
                1 if v in nl_out_set else 0,
                sum(1 for _, pm in pivots if (pm >> v) & 1) * 3 + sum(1 for r in rows if (r >> v) & 1),
            ))
            for pv in cv:
                if all(bin((pm ^ cr) & vm_all).count("1") - 1 <= K_lin for _, pm in pivots if (pm >> pv) & 1):
                    chosen = (r_idx, cr, pv); break
            if chosen is not None: break
        if chosen is None: break
        r_idx, pr, pv = chosen
        rows.pop(r_idx)
        for i in range(len(rows)):
            if (rows[i] >> pv) & 1: rows[i] ^= pr
        for i in range(len(pivots)):
            p0, pm = pivots[i]
            if (pm >> pv) & 1: pivots[i] = (p0, pm ^ pr)
        pivots.append((pv, pr))

    rej_Klin = len(rows)
    const_map, xor_nodes = {}, []
    pset = {p for p, _ in pivots}
    base_free = [v for v in range(n) if v not in pset]
    for pv, pm in pivots:
        rhs = (pm >> n) & 1
        ivs = [v for v in base_free if (pm >> v) & 1]
        if not ivs: const_map[pv] = rhs
        else: xor_nodes.append(MixedNode("XOR", pv, ivs, [1.0] * len(ivs), 1.0 if rhs == 0 else -1.0))

    cons_x = set()
    for m, cis in orig_xm:
        cm = m
        for pv, pm in pivots:
            if (cm >> pv) & 1: cm ^= pm
        if cm == 0: cons_x |= cis
        elif (cm & vm_all) == 0: return False, [], [], {}, [], {}, {}

    def _build_rem(cons_set):
        out = []
        for i, cl in enumerate(uq_clauses):
            if i in cons_set: continue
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

    cur_nodes = list(xor_nodes)
    cur_cons = set(cons_x)
    cur_free = list(base_free)
    cur_rem = _build_rem(cur_cons)
    if cur_rem is None: return False, [], [], {}, [], {}, {}
    cur_lvls = _toposort_nodes(cur_nodes)
    cur_geo = evaluate_mixed_dag_geometry(n, cur_lvls, cur_free, const_map, cur_rem)

    # Stage 2 (FIXED in v2): ONLY non-linear functional gates (AND / MAJ) whose output is free!
    # NEVER re-absorbs XOR equations rejected by Stage 1's K_lin cap!
    cf_set = set(cur_free)
    avail = [(g, cis) for g, cis in nl_gates if (g.out in cf_set) and not (cis & cur_cons)]

    abo = {g.out: g for g, _ in avail}
    ndep = {}
    def _gd(v, vis):
        if v not in abo: return 0
        if v in ndep: return ndep[v]
        if v in vis: return 999
        vis.add(v); d_v = 1 + max((_gd(iv, vis) for iv in abo[v].inputs), default=0); vis.remove(v)
        ndep[v] = d_v; return d_v
    for g, _ in avail: _gd(g.out, set())
    waves = defaultdict(list)
    for g, cis in avail: waves[ndep[g.out]].append((g, cis))

    rej_tauJ, rej_dead = 0, 0
    for wd in sorted(waves.keys()):
        if deadline is not None and time.perf_counter() > deadline:
            raise CompileTimeoutError("stage2")
        w_items = waves[wd]
        ac_items, tn = [], list(cur_nodes)
        for g, cis in w_items:
            if _toposort_nodes(tn + [g]) is not None:
                tn.append(g); ac_items.append((g, cis))
        if not ac_items: continue
        cn = cur_nodes + [g for g, _ in ac_items]
        clv = _toposort_nodes(cn)
        cc = cur_cons | set().union(*(cis for _, cis in ac_items))
        co = {g.out for g, _ in ac_items}
        cf = [v for v in cur_free if v not in co]
        cr = _build_rem(cc)
        if clv is not None and cr is not None:
            cg = evaluate_mixed_dag_geometry(n, clv, cf, const_map, cr)
            ok_w = (not use_guard) or ((cg["log10_J_min"] >= tau_J) and (cg["static_dead_frac"] == 0.0))
            if ok_w:
                cur_nodes, cur_lvls, cur_cons, cur_free, cur_rem, cur_geo = cn, clv, cc, cf, cr, cg
                continue
        for g, cis in ac_items:
            if deadline is not None and time.perf_counter() > deadline:
                raise CompileTimeoutError("stage2_ind")
            cn = cur_nodes + [g]; clv = _toposort_nodes(cn)
            if clv is None: continue
            cc = cur_cons | cis; cf = [v for v in cur_free if v != g.out]; cr = _build_rem(cc)
            if cr is None: continue
            cg = evaluate_mixed_dag_geometry(n, clv, cf, const_map, cr)
            if not use_guard:
                ok_g = True
            else:
                bad_j = cg["log10_J_min"] < tau_J
                bad_d = cg["static_dead_frac"] > 0.0
                if bad_j: rej_tauJ += 1
                if bad_d: rej_dead += 1
                ok_g = (not bad_j) and (not bad_d)
            if ok_g:
                cur_nodes, cur_lvls, cur_cons, cur_free, cur_rem, cur_geo = cn, clv, cc, cf, cr, cg

    return True, cur_lvls, cur_free, const_map, cur_rem, cur_geo, {
        "rej_Klin": rej_Klin, "rej_tauJ": rej_tauJ, "rej_dead": rej_dead
    }
