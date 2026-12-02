"""
Unified Geometry-Preserving Variable Elimination (GeoElim).

Domain-agnostic algorithm operating on ANY raw CNF without knowing whether it encodes
arithmetic circuits, Feistel/SPN ciphers, or mixed XOR+OR formulas.

Core mathematical unification:
  Every candidate variable elimination — whether a linear GF(2) XOR pivot of arity k
  or a non-linear functional gate (AND / MAJ) — reduces `d_free` by 1 while modifying
  the static mean-field Jacobian J_rms[v, j] = sqrt(E[(d sigma_v / d s_j)^2]) of the
  continuous relaxation:
    - XOR(k) local RMS gain:  g_XOR(k) = nu_0^((k-1)/2)   (exponential contraction in k!)
    - AND    local RMS gain:  g_AND    = sqrt(1 + nu)/2   (>= 0.5, non-vanishing!)
    - MAJ    local RMS gain:  g_MAJ    = sqrt(1 + nu^2)/2 (>= 0.5, non-vanishing!)

Unified representation:
  All accepted eliminations (linear XORs of arity k <= K_lin AND non-linear AND/MAJ gates)
  live inside a SINGLE acyclic MixedDAG compiled into parallel topological levels!

Two principled a priori acceptance criteria supported (compared in Phase 2):
  - Option A (Constrained Min-d):
      Accept elimination iff it strictly reduces d_free AND keeps
      static_log10_J_q(G) >= tau_J (testing q in {'min', 'p5'}, tau_J in {-2.0, -2.2, -2.5}).
  - Option B (Unified Linear-d Pareto Score):
      Minimizes S(G) = d_free - lam * static_log10_J_q(G)
      (since search volume is 2^{d_free}, its log is linear in d_free!).
      Accepts elimination iff S(G_new) < S(G_cur).
"""

from __future__ import annotations
import math
from collections import defaultdict
from typing import List, Tuple, Dict, Set, Optional
import numpy as np


class MixedNode:
    """Single node in the unified acyclic elimination DAG (AND, MAJ, or XOR of arity k)."""
    def __init__(
        self,
        kind: str,               # 'AND', 'MAJ', 'XOR'
        out: int,                # 0-indexed variable ID
        inputs: List[int],       # 0-indexed input variable IDs
        input_signs: List[float],# +1 / -1 for AND/MAJ; +1 for XOR
        const_sign: float = 1.0, # +1 (rhs=0) or -1 (rhs=1) for XOR
    ):
        self.kind = kind
        self.out = out
        self.inputs = inputs
        self.input_signs = input_signs
        self.const_sign = const_sign


# ---------------------------------------------------------------------------
# 1. Unified Extraction of Constants, Non-Linear Gates (AND/MAJ), and Linear XORs
# ---------------------------------------------------------------------------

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
                if uv in fixed and fixed[uv] != uval:
                    return False, {}, []
                fixed[uv] = uval; changed = True
            else:
                nxt.append(rem)
        cur = nxt
        if not changed: break
    return True, fixed, cur


def extract_all_structures(n: int, clauses: List[List[int]], max_xor_len: int = 4):
    """
    Extracts from unit-propagated CNF:
      - fixed_consts: dict var -> 0/1
      - nl_gates: list of (MixedNode [AND or MAJ], set of clause indices in `uq_clauses`)
      - xor_eqs: list of (var_list, rhs, set of clause indices in `uq_clauses`)
      - uq_clauses: deduplicated list of clauses after unit propagation
    """
    ok, fixed, cur = _unit_propagate_raw(n, clauses)
    if not ok:
        return False, {}, [], [], []

    # Deduplicate clauses as frozensets
    uq_sets: List[frozenset] = []
    seen = set()
    for cl in cur:
        ls = sorted(set(cl), key=lambda l: (abs(l), l))
        if len({abs(l) for l in ls}) != len(ls): continue  # tautology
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

    # 1. Non-linear AND & MAJ gates
    nl_gates: List[Tuple[MixedNode, Set[int]]] = []
    seen_nl_out: Set[int] = set()

    # AND: [o, -la, -lb], [-o, la], [-o, lb]
    for i, fs in enumerate(uq_sets):
        if len(fs) != 3: continue
        ls = list(fs)
        for pi in range(3):
            ol = ls[pi]
            if ol < 0: continue
            ov = ol - 1
            if ov in seen_nl_out: continue
            ot = [ls[j] for j in range(3) if j != pi]
            la, lb = -ot[0], -ot[1]
            c1, c2 = frozenset([-ol, la]), frozenset([-ol, lb])
            if c1 in ci_map and c2 in ci_map:
                node = MixedNode("AND", ov, [abs(la) - 1, abs(lb) - 1], [1.0 if la > 0 else -1.0, 1.0 if lb > 0 else -1.0])
                nl_gates.append((node, {i, ci_map[c1], ci_map[c2]}))
                seen_nl_out.add(ov)
                break

    # MAJ: 6 ternary clauses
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
                        seen_nl_out.add(ov)
                        found = True; break
                if found: break

    # 2. Complete linear XOR groups (length 2..max_xor_len)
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


# ---------------------------------------------------------------------------
# 2. Static Mean-Field Jacobian Evaluator on ANY Acyclic MixedDAG
# ---------------------------------------------------------------------------

def evaluate_mixed_dag_geometry(
    n: int,
    levels: List[List[MixedNode]],
    free_vars: List[int],
    const_map: Dict[int, int],
    rem_clauses: List[List[int]],
) -> Dict[str, float]:
    """
    Computes exact static a priori mean-field Jacobian quantities for ANY MixedDAG
    (containing arbitrary combinations of AND, MAJ, and k-input XOR nodes!).
    Returns:
      - d_free
      - log10_J_min, log10_J_p5 (5th percentile), log10_J_med
      - J_cv, static_dead_frac (RMS J < 1e-3), var_min
    """
    d = len(free_vars)
    if d == 0 or not rem_clauses:
        return {
            "d_free": float(d), "log10_J_min": 0.0, "log10_J_p5": 0.0,
            "log10_J_med": 0.0, "J_cv": 0.0, "static_dead_frac": 0.0, "var_min": 1.0,
        }

    nu0 = (0.85 ** 2) / 3.0  # E[s^2] for U[-0.85, 0.85]
    var_e = np.full(n, 1.0, dtype=np.float64)
    J2 = np.zeros((n, d), dtype=np.float64)
    for j, v in enumerate(free_vars):
        var_e[v] = nu0
        J2[v, j] = 1.0

    for lv in levels:
        for g in lv:
            if g.kind == "AND":
                a, b = g.inputs
                va, vb = var_e[a], var_e[b]
                var_e[g.out] = 0.25 * (1.0 + va + vb + va * vb)
                J2[g.out] = (0.25 * (1.0 + vb)) * J2[a] + (0.25 * (1.0 + va)) * J2[b]
            elif g.kind == "MAJ":
                a, b, c = g.inputs
                va, vb, vc = var_e[a], var_e[b], var_e[c]
                var_e[g.out] = 0.25 * (va + vb + vc + va * vb * vc)
                J2[g.out] = (
                    (0.25 * (1.0 + vb * vc)) * J2[a]
                    + (0.25 * (1.0 + va * vc)) * J2[b]
                    + (0.25 * (1.0 + va * vb)) * J2[c]
                )
            elif g.kind == "XOR":
                ivs = g.inputs
                vs = [var_e[iv] for iv in ivs]
                var_e[g.out] = float(np.prod(vs)) if vs else 1.0
                acc = np.zeros(d, dtype=np.float64)
                for p, iv in enumerate(ivs):
                    gain2 = 1.0
                    for q, vv in enumerate(vs):
                        if q != p: gain2 *= vv
                    acc += gain2 * J2[iv]
                J2[g.out] = acc

    g_var2 = np.zeros(d, dtype=np.float64)
    cl_vars = []
    for cl in rem_clauses:
        k = len(cl)
        sc = 2.0 ** (-k)
        w_cl = (2.0 * sc * sc) ** 2
        for l in cl:
            v = abs(l) - 1
            cl_vars.append(var_e[v])
            g_var2 += w_cl * J2[v]

    J_rms = np.sqrt(np.maximum(g_var2, 1e-30))
    logJ = np.log10(np.maximum(J_rms, 1e-15))
    j_mean = float(np.mean(J_rms))
    return {
        "d_free": float(d),
        "log10_J_min": float(np.min(logJ)),
        "log10_J_p5": float(np.percentile(logJ, 5)),
        "log10_J_med": float(np.median(logJ)),
        "J_cv": float(np.std(J_rms) / (j_mean + 1e-15)),
        "static_dead_frac": float(np.mean(J_rms < 1e-3)),
        "var_min": float(np.min(cl_vars)) if cl_vars else 1.0,
    }


def _toposort_nodes(nodes: List[MixedNode]) -> Optional[List[List[MixedNode]]]:
    """
    Returns parallel topological levels if `nodes` is acyclic, else None!
    """
    by_out = {g.out: g for g in nodes}
    state: Dict[int, int] = {}  # 0=unvisited, 1=visiting, 2=done
    lvl_of: Dict[int, int] = {}

    def dfs(v: int) -> int:
        if v not in by_out: return 0
        st = state.get(v, 0)
        if st == 1: return -1  # cycle!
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


# ---------------------------------------------------------------------------
# 3. Unified GeoElim Algorithm (Option A & Option B)
# ---------------------------------------------------------------------------

def run_geo_elim(
    n: int,
    clauses: List[List[int]],
    criterion: str = "option_b",   # 'option_a' (Constrained Min-d) or 'option_b' (Linear-d Pareto Score)
    g_min_local: float = 0.10,     # Local XOR Jacobian gain bound: nu0^((k-1)/2) >= g_min_local <=> K <= 4
    tau_J: float = -2.2,           # For Option A: minimum allowed static_log10_J_q
    lam: float = 15.0,             # For Option B: S(G) = d_free - lam * static_log10_J_q
    j_quantile: str = "p5",        # 'min' or 'p5' (5th percentile)
) -> Tuple[bool, List[List[MixedNode]], List[int], Dict[int, int], List[List[int]], Dict]:
    """
    Unified Geometry-Preserving Variable Elimination (GeoElim):

    Stage 1 (Jacobian-Bounded Bidirectional Linear GF(2) Reduction):
      - Derives maximum XOR pivot arity directly from the local mean-field Jacobian
        contraction bound:  nu_0^((k - 1)/2) >= g_min_local  (for g_min_local=0.10 => K=4).
      - Pivots NON-gate variables (v not in nl_out_set) FIRST so functional AND/MAJ gates
        stay intact for Stage 2; allows pivoting nl_out_set ONLY when a linear row has
        no other variable (e.g., backward ciphertext constraints in Feistel ciphers!).
      - Guarantees 100% soundness: any XOR equation not implied by accepted pivots keeps
        its original CNF clauses!

    Stage 2 (Geometry-Preserving Functional Gate Elimination):
      - Considers all remaining acyclic AND / MAJ gates whose output is STILL free
        (and whose elimination does not create a cycle with the Stage 1 XOR nodes!).
      - Groups them by topological level and greedily evaluates eliminating each wave
        (or gate batch) against the unified static Jacobian criterion:
          * Option A: accept iff d_free decreases AND static_log10_J_q >= tau_J (and static_dead_frac == 0)
          * Option B: accept iff S(G) = d_free - lam * static_log10_J_q strictly decreases!
      - Stops automatically when further elimination would violate the Jacobian geometry,
        keeping remaining variables as continuous checkpoints!
    """
    ok, fixed, nl_gates, xor_eqs, uq_clauses = extract_all_structures(n, clauses, max_xor_len=4)
    if not ok:
        return False, [], [], {}, [], {}

    # Derive exact max linear pivot arity K_lin from Jacobian contraction physics!
    nu0 = (0.85 ** 2) / 3.0
    # g_XOR(k) = nu0^((k-1)/2) >= g_min_local  =>  k <= 1 + 2 * log(g_min_local) / log(nu0)
    K_lin = max(1, int(math.floor(1.0 + 2.0 * math.log(max(g_min_local, 1e-6)) / math.log(nu0))))

    nl_out_set = {g.out for g, _ in nl_gates}
    vm_all = (1 << n) - 1

    # --- Stage 1: Jacobian-Bounded GF(2) Gauss-Jordan preferring pv not in nl_out_set ---
    orig_xor_masks = []
    for vs, rhs, cidxs in xor_eqs:
        m = (rhs & 1) << n
        for v in vs: m ^= (1 << v)
        orig_xor_masks.append((m, cidxs))

    pivots: List[Tuple[int, int]] = [(v, (val << n) | (1 << v)) for v, val in fixed.items()]
    rows = [m for m, _ in orig_xor_masks if m != 0]

    # Note: we track linear pivots while preserving acyclicity!
    # A linear pivot set (Gauss-Jordan reduced) is ALWAYS acyclic (depth 1 on free_vars)!
    # Later in Stage 2, if a free var `u` is eliminated by an NL gate `u = AND(a, b)`,
    # `a, b` must not depend on `u` (checked by exact _toposort_nodes!).
    while rows:
        clean = []
        for r in rows:
            if r == 0: continue
            if (r & vm_all) == 0: return False, [], [], {}, [], {}
            clean.append(r)
        rows = clean
        if not rows: break

        rows.sort(key=lambda r: bin(r & vm_all).count("1"))
        chosen = None
        for r_idx, cand_r in enumerate(rows):
            deg_r = bin(cand_r & vm_all).count("1") - 1
            if deg_r > K_lin:
                break
            vm = cand_r & vm_all
            cand_vars = [v for v in range(n) if (vm >> v) & 1]
            # UNIFIED PIVOT PRIORITY:
            # 1. Strongly prefer variables NOT in nl_out_set (0 vs 1) so AND/MAJ gates remain usable!
            # 2. Within same class, minimize Markowitz fill-in!
            cand_vars.sort(
                key=lambda v: (
                    1 if v in nl_out_set else 0,
                    sum(1 for _, pm in pivots if (pm >> v) & 1) * 3 + sum(1 for r in rows if (r >> v) & 1),
                )
            )
            for pv in cand_vars:
                ok_deg = True
                for _, pm in pivots:
                    if (pm >> pv) & 1:
                        if bin((pm ^ cand_r) & vm_all).count("1") - 1 > K_lin:
                            ok_deg = False; break
                if ok_deg:
                    chosen = (r_idx, cand_r, pv)
                    break
            if chosen is not None:
                break
        if chosen is None:
            break

        r_idx, piv_row, pv = chosen
        rows.pop(r_idx)
        for i in range(len(rows)):
            if (rows[i] >> pv) & 1: rows[i] ^= piv_row
        for i in range(len(pivots)):
            p0, pm = pivots[i]
            if (pm >> pv) & 1: pivots[i] = (p0, pm ^ piv_row)
        pivots.append((pv, piv_row))

    # Extract constants & linear XOR MixedNodes from Stage 1
    const_map: Dict[int, int] = {}
    xor_nodes: List[MixedNode] = []
    piv_set = {p for p, _ in pivots}
    base_free = [v for v in range(n) if v not in piv_set]
    for pv, pm in pivots:
        rhs = (pm >> n) & 1
        in_vs = [v for v in base_free if (pm >> v) & 1]
        if len(in_vs) == 0:
            const_map[pv] = rhs
        else:
            xor_nodes.append(MixedNode("XOR", pv, in_vs, [1.0] * len(in_vs), 1.0 if rhs == 0 else -1.0))

    # Determine which CNF clause indices are strictly implied by Stage 1 pivots!
    consumed_xor_cidxs: Set[int] = set()
    for m, cidxs in orig_xor_masks:
        cm = m
        for pv, pm in pivots:
            if (cm >> pv) & 1: cm ^= pm
        if cm == 0:
            consumed_xor_cidxs |= cidxs
        elif (cm & vm_all) == 0:
            return False, [], [], {}, [], {}

    def _build_rem_clauses(consumed_cidxs: Set[int]) -> Optional[List[List[int]]]:
        rem = []
        for idx, cl in enumerate(uq_clauses):
            if idx in consumed_cidxs: continue
            sat, ncl = False, []
            for l in cl:
                v = abs(l) - 1
                if v in const_map:
                    if (l > 0 and const_map[v] == 1) or (l < 0 and const_map[v] == 0):
                        sat = True; break
                else:
                    ncl.append(l)
            if sat: continue
            if not ncl: return None
            rem.append(ncl)
        return rem

    # Current accepted state after Stage 1
    cur_nodes = list(xor_nodes)
    cur_consumed = set(consumed_xor_cidxs)
    cur_free = list(base_free)
    cur_rem = _build_rem_clauses(cur_consumed)
    if cur_rem is None:
        return False, [], [], {}, [], {}
    cur_levels = _toposort_nodes(cur_nodes)
    assert cur_levels is not None
    cur_geo = evaluate_mixed_dag_geometry(n, cur_levels, cur_free, const_map, cur_rem)

    q_key = "log10_J_min" if j_quantile == "min" else "log10_J_p5"

    def _score(geo: Dict[str, float]) -> float:
        return geo["d_free"] - lam * geo[q_key]

    # --- Stage 2: Geometry-Preserving Functional Gate Elimination (AND / MAJ / residual XOR) ---
    # Collect ALL remaining unconsumed deterministic gates whose output is STILL in cur_free:
    #   1. All non-linear AND / MAJ gates
    #   2. Any unconsumed local XOR equation (arity 2 or 3) — picking its highest-indexed free var as output
    cur_free_set = set(cur_free)
    avail_nl: List[Tuple[MixedNode, Set[int]]] = [
        (g, cidxs) for g, cidxs in nl_gates
        if (g.out in cur_free_set) and not (cidxs & cur_consumed)
    ]
    used_stage2_outs = {g.out for g, _ in avail_nl}
    for vs, rhs, cidxs in xor_eqs:
        if cidxs & cur_consumed:
            continue
        free_in_vs = [v for v in vs if v in cur_free_set and v not in used_stage2_outs]
        if not free_in_vs:
            continue
        out_v = max(free_in_vs)
        in_vs = [v for v in vs if v != out_v and v not in const_map]
        # Adjust rhs for any constant variables in vs
        adj_rhs = rhs
        for v in vs:
            if v in const_map:
                adj_rhs ^= const_map[v]
        if 1 <= len(in_vs) <= 3:
            g_xor = MixedNode("XOR", out_v, in_vs, [1.0] * len(in_vs), 1.0 if adj_rhs == 0 else -1.0)
            avail_nl.append((g_xor, cidxs))
            used_stage2_outs.add(out_v)

    # Compute natural topological waves of avail_nl (so we eliminate shallowest gates first!)
    nl_by_out = {g.out: (g, cidxs) for g, cidxs in avail_nl}
    nl_depth: Dict[int, int] = {}

    def _get_nl_depth(v: int, visiting: Set[int]) -> int:
        if v not in nl_by_out: return 0
        if v in nl_depth: return nl_depth[v]
        if v in visiting: return 999
        visiting.add(v)
        g, _ = nl_by_out[v]
        d_v = 1 + max((_get_nl_depth(iv, visiting) for iv in g.inputs), default=0)
        visiting.remove(v)
        nl_depth[v] = d_v
        return d_v

    for g, _ in avail_nl:
        _get_nl_depth(g.out, set())

    # Group available NL gates by topological wave
    waves: Dict[int, List[Tuple[MixedNode, Set[int]]]] = defaultdict(list)
    for g, cidxs in avail_nl:
        waves[nl_depth[g.out]].append((g, cidxs))

    # Iteratively try adding waves (and if a whole wave fails, try individual gates in that wave!)
    nl_accepted_count = 0
    for w_d in sorted(waves.keys()):
        wave_items = waves[w_d]
        # First filter out any gate that would create a cycle with cur_nodes
        acyclic_items = []
        test_nodes = list(cur_nodes)
        for g, cidxs in wave_items:
            if _toposort_nodes(test_nodes + [g]) is not None:
                test_nodes.append(g)
                acyclic_items.append((g, cidxs))
        if not acyclic_items:
            continue

        # Try accepting the entire acyclic wave at once (fast!)
        cand_nodes = cur_nodes + [g for g, _ in acyclic_items]
        cand_levels = _toposort_nodes(cand_nodes)
        cand_consumed = cur_consumed | set().union(*(cidxs for _, cidxs in acyclic_items))
        cand_outs = {g.out for g, _ in acyclic_items}
        cand_free = [v for v in cur_free if v not in cand_outs]
        cand_rem = _build_rem_clauses(cand_consumed)
        if cand_levels is not None and cand_rem is not None:
            cand_geo = evaluate_mixed_dag_geometry(n, cand_levels, cand_free, const_map, cand_rem)
            accept_wave = False
            if criterion == "option_a":
                accept_wave = (cand_geo[q_key] >= tau_J) and (cand_geo["static_dead_frac"] == 0.0)
            else:
                accept_wave = _score(cand_geo) < _score(cur_geo)
            if accept_wave:
                cur_nodes, cur_levels, cur_consumed, cur_free, cur_rem, cur_geo = (
                    cand_nodes, cand_levels, cand_consumed, cand_free, cand_rem, cand_geo
                )
                nl_accepted_count += len(acyclic_items)
                continue

        # If whole wave violated the geometric bound, try individual gates greedily!
        for g, cidxs in acyclic_items:
            cn = cur_nodes + [g]
            clv = _toposort_nodes(cn)
            if clv is None: continue
            cc = cur_consumed | cidxs
            cf = [v for v in cur_free if v != g.out]
            cr = _build_rem_clauses(cc)
            if cr is None: continue
            cg = evaluate_mixed_dag_geometry(n, clv, cf, const_map, cr)
            ok_g = ((cg[q_key] >= tau_J) and (cg["static_dead_frac"] == 0.0)) if criterion == "option_a" else (_score(cg) < _score(cur_geo))
            if ok_g:
                cur_nodes, cur_levels, cur_consumed, cur_free, cur_rem, cur_geo = cn, clv, cc, cf, cr, cg
                nl_accepted_count += 1

    meta = {
        "K_lin": K_lin,
        "xor_nodes": len(xor_nodes),
        "nl_nodes": nl_accepted_count,
        "levels": len(cur_levels),
        "d_free": len(cur_free),
        "m_rem": len(cur_rem),
        **cur_geo,
    }
    return True, cur_levels, cur_free, const_map, cur_rem, meta
