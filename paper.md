# The Hidden Entropic Bias of Clause-Squared Continuous SAT Relaxations

*December 2026*

## Abstract

Logically equivalent encodings of the same Boolean constraint can induce sharply different continuous optimization landscapes. We show that squaring individual clause penalties ($`E_{\mathrm{sq\_cl}}`$) introduces an exact hidden entropic bias: for any set of non-negative clause violations $`\{K_v\}`$ with sum $`S_F`$, $`E_{\mathrm{sq\_cl}} = S_F^2 e^{-H_2(p)}`$, where $`H_2(p)`$ is the Rényi-2 entropy of the normalized violations. On canonical $`k`$-input Boolean blocks sharing a variable support, transforming to natural coordinates $`\theta_i = \mathrm{arctanh}(h_i)`$ yields a Gibbs exponential family in which $`H_2`$ is radially non-increasing from the origin ($`\theta^\top \nabla_\theta H_2(\theta) \le 0`$) and has negative-semidefinite origin Hessian $`-2\,\mathrm{Cov}_{\mathrm{Unif}(F)}(v)`$, explaining why clause-squared descent retains an inward entropy-maximizing pull even when the origin is not a local minimum.

Along the origin-invariant interpolation $`\widetilde{E}_\alpha = \alpha S_F^2 + (1-\alpha) m\,E_{\mathrm{sq\_cl}} = S_F^2[1 + (1-\alpha)\chi^2(p \| U_F)]`$, balanced non-degenerate origin minima lose positive definiteness at $`\alpha^* = 2 - m/\lambda_{\min}(G_F)`$. Using a fused Triton GPU engine (36×–159× faster than our clause-level PyTorch reference), we test this theory across all 8,008 four-input $`(k=4, |F|=10)`$ predicates, 55 standard and 14 larger/full EPFL circuits ($`d \le 2{,}142`$), and four optimizers (Heun, normalized GD, momentum, Adam). Early-step zero-hit and matched common-failure audits together with direct spin measurements establish three dynamical regimes (interior stagnation, premature corner lock-in, and controlled exploration), while stop-gradient ablations show that the direct entropic gradient $`-S_b^2\nabla w_b`$ is the primary driver under normalized and adaptive optimizers (and acts synergistically with block reweighting under unnormalized Heun). Finally, on the 2,142-variable `voter` circuit where fixed $`\alpha = 0.90`$ stalls at 16.4% violated blocks, static spectral inspection predicts 447 blocks with $`\alpha_b^* > 0.90`$; adapting $`\alpha_b = \max(0.90, \alpha_b^*)`$ lowers violations to **3.77%** (NormGD) and **3.76%** (Adam), outperforming both pure aggregation (5.02% / 5.45%) and matched-disjoint random controls modifying 447 non-spectral blocks (15.92% / 16.15%, 0% overlap).

---

## 1. Introduction and Scope

Continuous relaxations of Boolean satisfiability embed discrete assignments $`x \in \{0,1\}^n`$ into spins $`h \in [-1,1]^n`$ ($`\sigma_i = 1 - 2x_i`$) and minimize a smooth violation energy. On a canonical $`k`$-input Boolean block with forbidden set $`F \subseteq \{-1,+1\}^k`$ ($`m = |F| \ge 2`$), clause-squared ($`E_{\mathrm{sq\_cl}} = \sum_{v\in F} K_v^2`$) and block-squared ($`E_{\mathrm{sq\_agg}} = S_F^2`$) energies take identical values on all Boolean corners (0 on solutions, 1 on forbidden corners), yet diverge sharply inside $`(-1, 1)^k`$ (up to an $`m\times`$ interior discount).

![Figure 1: 2D Energy and Rényi-2 Landscapes](figures/fig1_landscapes.png)

*Scope note:* Our goal is an analytical and controlled empirical study of continuous relaxation geometry, not wall-clock competition with discrete CDCL solvers. On the 30 standard EPFL LUT-6 benchmarks, single-core `CaDiCaL 1.9.5` solves every instance in 0.57–2.46 ms (and proves UNSAT), whereas our fused Triton GPU engine reaches its first SAT hit in 2.6–12.4 ms across 4,096 parallel trajectories and remains incomplete.

---

## 1.5. Related Work and Novelty Boundary

- **Clause-squared continuous SAT & Hessian destabilization:** Ercsey-Ravasz & Toroczkai (2011, 2012) introduced CTDS/ERT; Molnár & Ercsey-Ravasz (2013) studied asymmetric trap-free neural dynamics; Molnár et al. (2018, DOI `10.1038/s41467-018-07327-2`) explicitly identified central trapping near the hypercube origin in clause-squared MaxSAT landscapes, introduced a repulsive center potential ($`b`$), and documented the negative trade-off of over-correction; Yamashita, Suzuki, & Aihara (2020, NOLTA2020, DOI `10.34385/proc.74.B4L-B-1`) analyzed local-minimum stability via Hessian eigenvalues and dynamic weight destabilization.
- **Multilinear relaxations, formula transformations, & selective aggregation:** FourierSAT (Kyrillidis et al., 2020, 2021) introduced multilinear Walsh–Fourier relaxations; Zhang et al. (2025, `arXiv:2506.00674`) studied unconstrained squared multilinear penalties ($`E_{\mathrm{sq\_agg}}`$ on isolated blocks) enabling optimizers such as Adam; Karalias et al. (NeurIPS 2026) developed a unified framework on expected unsatisfied clauses (clausewise Fourier objectives), symmetry-induced invariant trapping subspaces, and SAT preprocessing transformations; Ahmed, Chang, & Van den Broeck (AISTATS 2023) selectively aggregated decomposed neuro-symbolic constraints via conditional mutual information and tractable probabilistic circuits.
- **Mathematical foundations:** The dispersion ratio $`J(K) = (\sum_v K_v)^2 / (m \sum_v K_v^2) = e^{H_2(p)}/m`$ is the classical Jain fairness index (Jain, Chiu, & Hawe, 1984, DEC-TR-301 / `arXiv:cs/9809099`), and $`H_2(\theta) = 2\ln Z(\theta) - \ln Z(2\theta)`$ applies established Rényi-2 identities for exponential families (Rényi, 1961; Nielsen & Nock, 2011/2012).
- **Novelty boundary:** Previous work identified central trapping and over-correction trade-offs, Hessian-based destabilization via dynamic weights, symmetry traps and formula transformations, and multilinear/squared-multilinear relaxations. To the best of our knowledge, prior work has not explicitly characterized clause-squared SAT energies through the Rényi-2 entropy of normalized clause violations, connected this decomposition to explicit static canonical-block spectral thresholds $`\alpha^*`$, or experimentally isolated the resulting entropic gradient from dynamic block reweighting. Our contribution is this unified information-geometric characterization and its application to theory-guided selective spectral regularization, validated via stop-gradient ablations and matched-random controls.

---

## 2. Theory: The Hidden Entropic Bias, Gibbs Geometry, and Chi-Squared Regularization

- **Proposition 1 (Variance and Rényi-2 Violation-Dispersion Identity — General Non-Negative Penalties):** For any collection of $`m \ge 2`$ non-negative penalties $`\{K_v\}`$ with $`S_F = \sum_v K_v > 0`$, $`\bar{K} = S_F/m`$, $`p_v = K_v/S_F`$, and $`H_2(p) = -\ln\sum_v p_v^2 \in [0, \ln m]`$:

```math
E_{\mathrm{sq\_cl}} = \frac{S_F^2}{m} + \sum_v (K_v - \bar{K})^2 = S_F^2 e^{-H_2(p)}, \qquad -\nabla \ln E_{\mathrm{sq\_cl}} = -\nabla \ln E_{\mathrm{sq\_agg}} + \nabla H_2(p).
```

  *(This algebraic identity — equivalently $`E_{\mathrm{sq\_cl}} = S_F^2/(m\,J(K))`$ in terms of Jain's fairness index $`J(K) = e^{H_2(p)}/m`$ (Jain et al., 1984) — holds for arbitrary non-negative penalties; exact Boolean-corner equivalence and Propositions 2–4 below rely on the canonical block structure sharing a $`k`$-variable support.)*

- **Proposition 2 (Gibbs Representation & Global Radial Monotonicity on Canonical Blocks):** In natural coordinates $`\theta_i = \mathrm{arctanh}(h_i)`$ with $`Z(\theta) = \sum_{v\in F} e^{v^\top\theta}`$ (applying the established exponential-family Rényi-2 identity of Nielsen & Nock, 2011):
  1. $`p_v(\theta) = e^{v^\top\theta}/Z(\theta)`$ and $`H_2(\theta) = 2\ln Z(\theta) - \ln Z(2\theta)`$;
  2. $`\theta^\top \nabla_\theta H_2(\theta) = 2\theta^\top[\nabla_\theta \ln Z(\theta) - \nabla_\theta \ln Z(2\theta)] \le 0`$ globally on $`\mathbb{R}^k`$;
  3. $`\nabla_h^2 H_2(0) = \nabla_\theta^2 H_2(0) = -2(G_F/m - s_F s_F^\top/m^2) = -2\,\mathrm{Cov}_{\mathrm{Unif}(F)}(v) \preceq 0`$ for *every* canonical block $`F`$.

- **Proposition 3 (Origin Spectral Criterion) & Corollary 1:** $`\nabla E_{\mathrm{sq\_cl}}(0) = 2\cdot 4^{-k} s_F`$ and $`\nabla^2 E_{\mathrm{sq\_cl}}(0) = 2\cdot 4^{-k}(2G_F - m I_k)`$, so $`h = 0`$ is a non-degenerate strict local minimum iff $`s_F = 0`$ and $`\lambda_{\min}(G_F) > m/2`$. For $`\mathrm{XOR}_k`$ ($`k \ge 3`$), $`m = 2^{k-1}`$ and $`G_F = m I_k`$, giving $`\nabla^2 E_{\mathrm{sq\_cl}}(0) = 2\cdot 4^{-k}(m I_k) = \mathbf{2^{-k} I_k} \succ 0`$. Under $`E_{\mathrm{sq\_agg}}`$, $`\nabla^2 E_{\mathrm{sq\_agg}}(0) = 2\cdot 4^{-k}(m(G_F - mI_k) + s_F s_F^\top)`$, which can never be positive-definite when $`s_F = 0`$ (though nonlinear reconvergent DAG composition breaks multilinearity, motivating empirical validation).

- **Proposition 4 (Chi-Squared Representation & Origin Stability Threshold):** Along $`\widetilde{E}_\alpha(h) = \alpha E_{\mathrm{sq\_agg}}(h) + (1-\alpha)m\,E_{\mathrm{sq\_cl}}(h)`$:

```math
\widetilde{E}_\alpha(h) = S_F(h)^2\big[1 + (1-\alpha)\chi^2(p(h) \| U_F)\big] = S_F(h)^2\big[1 + (1-\alpha)(me^{-H_2(p(h))}-1)\big],
```

```math
\nabla^2 \widetilde{E}_\alpha(0) = m\cdot 4^{-k}\left[(4-2\alpha)G_F + \frac{2\alpha}{m} s_F s_F^\top - 2m I_k\right].
```

  Balanced origin minima lose positive definiteness at $`\alpha^* = 2 - m/\lambda_{\min}(G_F) \in (0, 1]`$. On a violated Boolean corner ($`S_F = 1, E_{\mathrm{sq\_cl}} = 1`$), $`\widetilde{E}_\alpha = \alpha + (1-\alpha)m`$ (e.g., 1.7, 1.9, 4.1, 7.3 at $`\alpha = 0.90`$ for $`m = 8, 10, 32, 64`$), preserving the exact SAT solution set ($`\widetilde{E}_\alpha = 0`$) while weighting violated blocks linearly in $`m`$ at Boolean corners.

- **Exact Stop-Gradient Decomposition:** Writing $`\widetilde{E}_{\alpha,b} = w_b(h) S_b(h)^2`$ with $`w_b(h) = 1 + (1-\alpha)\chi^2(p_b \| U_{F_b})`$,

```math
\nabla \widetilde{E}_{\alpha,b} = \underbrace{w_b(h)\,\nabla(S_b^2)}_{\text{dynamic block reweighting}} + \underbrace{S_b^2\,\nabla w_b(h)}_{\text{direct entropic gradient}},
```

  whose stop-gradient components obey $`g_{\mathrm{reweight}} + g_{\mathrm{entropic}} - g_{\mathrm{sq\_agg}} = g_{\widetilde{E}_\alpha}`$ identically (verified numerically to $`< 3\times 10^{-7}`$).

---

## 3. Fused Single-Pass Triton GPU Engine

Relative to our clause-level PyTorch reference on an NVIDIA Tesla T4 ($`B = 4{,}096`$ parallel trajectories), our wire-major fused Triton 3.8 block kernel + 128-bit truth-table SAT checker achieves:
- **36.27× speedup** on `square_sz_o0_12` ($`d = 28`$): `26.646 → 0.735 ms/step`;
- **159.51× speedup** on `square_sz_o0_20` ($`d = 118`$, 5,339 clauses): `188.302 → 1.180 ms/step`;
- Exact float32 gradient agreement across all six policies (`1.1e-7` to `2.6e-7` relative error).

---

## 4. Census, Three-Regime Dynamics, and Causal Isolation

1. **Exhaustive 8,008-Predicate 4D Census (50 $`B_4`$ Orbits, 150 Circuits):** Only 1.3% of $`(k=4, |F|=10)`$ predicates have a strict origin minimum (`Pred-Min` $`\lambda_{\min} = 8`$, `StrictMin-Weak` $`\lambda_{\min} = 10 - 2\sqrt{5} \approx 5.528`$), and 0.6% are origin saddles (`Pred-Saddle` $`\lambda_{\min} = 8 - 4\sqrt{2} \approx 2.343`$). Unscaled $`E_{\mathrm{sq\_cl}}`$ averages `0.27%` (105/150 solved) and $`m\,E_{\mathrm{sq\_cl}}`$ averages `11.56%` unweighted / `13.41%` weighted (113/150 solved), while $`E_{\mathrm{sq\_agg}}`$ (`12.75%` / `14.08%`, 150/150) and $`\widetilde{E}_{0.90}`$ (`19.96%` / `22.03%`, 150/150, 50/50 orbit wins) dominate across all four geometric classes.
2. **Early-Step Zero-Hit, Matched Common-Failure, and Direct Spin-Polarization Audits (30 EPFL LUT-6, `noERT`):**
   - In Session E the cumulative hit counter was updated every 6 steps while instantaneous state checks at $`t = 5`$ already register hits on the easiest circuits; restricting strictly to the **16/30 (NormGD)** and **11/30 (Heun)** instances with zero observed hits at both $`t = 0`$ and $`t = 5`$ across all formulations, $`H_2/\ln m_b`$ already separates sharply at $`t = 5`$ (NormGD: `0.671 → 0.865–0.874` vs. `0.654–0.660` vs. `0.822–0.829`; Heun: `0.670 → 0.760–0.925` vs. `0.659–0.668` vs. `0.828–0.832`), matching the common-failure intersection at $`t = 5`$.
   - On matched common-failure trajectories with identical initial conditions at $`t = 120`$ (NormGD), direct Boolean spin measurements confirm three dynamical regimes:
     - **Interior stagnation** ($`E_{\mathrm{sq\_cl}} / m_b E_{\mathrm{sq\_cl}}`$): $`|z| = 0.204 / 0.162`$, $`|z| > 0.90 = 7.8\% / 5.6\%`$, $`H_{\mathrm{spin}} = 0.882 / 0.916`$ bits, `6.0–11.7` flips/var;
     - **Premature corner lock-in** ($`E_{\mathrm{sq\_agg}} / \text{reweight}`$): $`|z| = 0.925 / 0.938`$, $`|z| > 0.90 = 86.4\% / 87.2\%`$, $`H_{\mathrm{spin}} = 0.108 / 0.098`$ bits, `0.38–0.49` flips/var;
     - **Controlled exploration** ($`\text{entropic} / \widetilde{E}_{0.90}`$): $`|z| = 0.820 / 0.884`$, $`|z| > 0.90 = 58.9\% / 74.0\%`$, $`H_{\mathrm{spin}} = 0.322 / 0.194`$ bits, `0.60–0.63` flips/var, lowest rounded unsat (`0.14%–0.16%`).

![Figure 2: Early-Step, Matched Common-Failure Rényi-2, and Direct Spin Polarization](figures/fig2_entropy_and_spins.png)

3. **Stop-Gradient Causal Ablation:** Under NormGD, dynamic block reweighting adds only `+0.18 pp` on the 50 $`B_4`$ orbits and `+1.30–1.37 pp` on EPFL, whereas the direct entropic gradient (`entropic`) drives `+8.54 pp` (**50W/0T/0L** across all 50 orbits) and `+17.45–17.75 pp` (**28W/2T/0L** on EPFL). Under unnormalized Heun, mean-normalized reweighting changes hit rates by `-0.05 pp` (EPFL) and `+0.30 pp` (orbits), while both terms act synergistically in conservative $`\widetilde{E}_{0.90}`$ (`44.56%` on EPFL vs. `37.89%` for `entropic` alone, and `19.96%` on orbits).

![Figure 3: Stop-Gradient Causal Ablation](figures/fig3_causal_ablation_m2.png)

---

## 5. Fixed-Parameter Transfer, Optimizer Robustness, and Scaling

- **Interpolation sweep & fixed-parameter transfer ($`\alpha = 0.90`$):** Sweeping $`\alpha \in [0, 1]`$ on 4D predicates (`StrictMin-Weak` $`\alpha^* \approx 0.191`$, `Pred-Min` $`\alpha^* = 0.750`$, `XOR4` $`\alpha^* = 1.000`$, `Pred-Saddle`) motivates fixing $`\alpha = 0.90`$ without retuning, winning **50/50** $`B_4`$ orbits (`19.96%` vs. `12.75%`, and `18.51%` when gradient-norm matched) and **41/45** standard EPFL LUT-6 runs (`36.77%` all-55 / `41.50%` LUT-6 vs. `29.67% / 32.83%` for $`E_{\mathrm{sq\_agg}}`$; `55/55` runs and `54/54` distinct CNFs solved vs. `38/55` runs and `37/54` distinct CNFs for $`E_{\mathrm{sq\_cl}}`$; 6-circuit cluster-bootstrap 95% CI $`[+3.74, +12.13]`$ pp; strictly positive across all 6 LOCO folds). Under unnormalized Heun, rescaling $`\widetilde{E}_{0.90}`$ to match initial $`\|\nabla E_{\mathrm{sq\_agg}}\|`$ (`reg_090_gnorm`) yields `24.21%` (55/55 runs, 54/54 distinct CNFs; `26.15%` LUT-6), highlighting step-size/scale sensitivity under unnormalized integrators.

![Figure 4: Origin Stability Transition and 8,008-Predicate Census](figures/fig4_spectral_transition.png)

![Figure 5: Fixed-Parameter Transfer on 55 Standard EPFL Instances](figures/fig5_epfl_benchmarks.png)

- **Optimizer & long-horizon generalization (`check_every = 1`, 0/420 monotonicity violations):** Across Adam (`lr=0.05/0.10`, $`T = 120/500`$), Normalized Momentum ($`\eta = 0.20, \mu = 0.70`$), and NormGD ($`\eta = 0.20`$, $`T = 120/500`$), `entropic` beats `reweight` by `+14.6` to `+19.6 pp` everywhere (`54.26%` on Adam $`T = 500`$, `54.14%` on Momentum, `55.01%` on NormGD $`T = 500`$), and the three Rényi-2 regimes persist unchanged under Adam (`0.875` vs. `0.057` vs. `0.401 / 0.215`).
- **Large/full EPFL circuits (14 circuits, 11 families, 42 runs covering 37 distinct CNFs, $`d = 45`$ to $`2{,}142`$, $`T = 1{,}000`$):** `entropic` achieves the highest mean trajectory hit rate (`36.88% / 37.81%`) and $`\widetilde{E}_{0.90}`$ solves the most runs (**35/42** vs. 30/42 for $`E_{\mathrm{sq\_agg}}`$ and 15–17/42 for $`E_{\mathrm{sq\_cl}}`$) and the most **distinct CNF formulas** (**31/37** vs. 26/37 for $`E_{\mathrm{sq\_agg}}`$, 28/37 for `entropic`, and 11–13/37 for $`E_{\mathrm{sq\_cl}}`$, identically under both NormGD and Adam) with lowest mean final unsat (`3.59% / 3.65%`) — uniquely solving 3/3 instances of the 519-variable barrel shifter `bar_sz_all` (24,960 clauses). Leave-one-family-out across all 11 families is strictly positive (`+6.85` to `+12.70 pp`). Counter-cases: `max_sz_all` ($`d = 891`$, 508 compiled blocks, 0 strict minima, $`\bar{m}_b = 22.4`$) favors $`E_{\mathrm{sq\_cl}}`$ (`94.9% / 87.4%`), whereas `voter_sz_all` ($`d = 2{,}142`$, 66,928 clauses) stalls at `16.42% / 16.60%` unsat under fixed $`\widetilde{E}_{0.90}`$ vs. `5.02% / 5.45%` under $`E_{\mathrm{sq\_agg}}`$.
- **Controlled synthetic scaling ($`d = 32 \to 256`$, $`T = 1{,}000`$):** Exact SAT hits drop to `0/15` at $`d = 256`$ for all methods, while final violated blocks maintain a steady gap across all four scales (`34.9% / 31.6%` for $`E_{\mathrm{sq\_cl}}`$, `18.5%` for $`E_{\mathrm{sq\_agg}}/\text{reweight}`$, `16.4%–16.7%` for $`\text{entropic}/\widetilde{E}_{0.90}`$).

![Figure 6: Large EPFL Circuits and Controlled Synthetic Scaling](figures/fig6_scale_and_optimizers.png)

---

## 6. Theory-Guided Spectral-Adaptive Intervention & Placebo Control on `voter`

`voter_sz_all` ($`d = 2{,}142`$, 1,142 blocks) is a 1,001-input, single-output majority circuit: the three seeds (`100, 101, 102`) generate target outputs `1, 0, 1` (**2 distinct CNFs** tested under 3 independent trajectory initializations/draws), and forward evaluation of random primary inputs trivially satisfies either output. Static spectral inspection identifies **517 strict origin minima (45.3%)**, including **447 blocks** with $`\alpha_b^* > 0.90`$ (442 with $`\alpha_b^* = 1.000`$). Applying the static per-block rule $`\alpha_b = \max(0.90, \alpha_b^*)`$ (when $`s_{F_b} = 0`$ and $`\lambda_{\min}(G_{F_b}) > m_b/2`$, else 0.90) and comparing against three matched-random controls modifying the exact same 447-block count and $`\alpha_b`$ multiset:

| Policy | Mod. blks | Spectral overlap | NormGD unsat (SD) | Adam unsat (SD) | Best min (NG / Adam) | $`H_2`$ (NG) |
|---|---:|---:|---:|---:|---:|---:|
| $`\widetilde{E}_{0.90}`$ (baseline) | 0 | 0.0 (0%) | 16.42% (0.02%) | 16.60% (0.02%) | 149.3 / 154.3 | 0.414 |
| `random_matched_disj` | 447 | 0.0 (0%) | 15.92% (0.07%) | 16.15% (0.09%) | 136.6 / 144.6 | 0.394 |
| `random_matched_pool` | 447 | 186.2 (42%) | 11.70% (0.29%) | 12.00% (0.32%) | 100.2 / 104.9 | 0.321 |
| `random_unmatched` | 447 | 172.9 (39%) | 11.16% (0.36%) | 11.39% (0.38%) | 92.4 / 98.9 | 0.310 |
| $`E_{\mathrm{sq\_agg}}`$ (all $`\alpha = 1`$) | 1,142 | 447.0 (+695) | 5.02% (0.02%) | 5.45% (0.03%) | 36.3 / 41.0 | 0.048 |
| **`spectral` (Prop. 4)** | **447** | **447.0 (100%)** | **3.77%** (0.01%) | **3.76%** (0.03%) | **20.7 / 22.3** | 0.119 |

Modifying 447 matched non-spectral blocks (`0%` overlap) barely improves over baseline (`-0.50 / -0.45 pp`), whereas targeting the exact 447 blocks predicted by Proposition 4 neutralizes positive-definite origin curvature on those blocks, cuts violations by **77%** relative to fixed $`\widetilde{E}_{0.90}`$ (identical within `0.05 pp` when deduplicated to the 2 distinct CNFs), beats all 9/9 individual draws of every random control on both optimizers, and lowers violations by **25–31%** below pure $`E_{\mathrm{sq\_agg}}`$ (retaining $`\alpha = 0.90`$ on the remaining 695 blocks below the 0.90 threshold).

![Figure 7: Causal Placebo Control on voter_sz_all](figures/fig7_voter_placebo.png)

---

## Reproducibility

Frozen SHA-256 digests:
- `geo_elim.py`: `eeb9b7321a2ed52388e2354482c9b09ba0e329ff37bcea5382fd5429a7390371`
- `geo_elim_v2.py`: `96ec61d2dcd70f6867ea362f394d1c342ae511dd548ec56f9bae0d0f3c0b4c86`
- `prereg_exp2_exp3.json`: `93ad4e37ece2e2bdffde769773a8e071b8644bc3fb8f70c0fb4461a2105102a7`

All code, Triton kernels, analysis scripts, figure generators, and raw JSON logs are publicly available at [https://github.com/TheyCallMeCheng/entropic-bias-continuous-sat](https://github.com/TheyCallMeCheng/entropic-bias-continuous-sat). See the full 26-page typeset paper in [`paper.pdf`](paper.pdf) (with Appendix A–B and 19 references) and reproduction commands in [`README.md`](README.md).
