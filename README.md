# The Hidden Entropic Bias of Clause-Squared Continuous SAT Relaxations

This repository (`https://github.com/TheyCallMeCheng/entropic-bias-continuous-sat`) contains the paper, vector figures, fused Triton GPU kernels, CPU/GPU verification scripts, pre-specification artifact, and raw benchmark logs for:

> **The Hidden Entropic Bias of Clause-Squared Continuous SAT Relaxations** — read the full typeset paper in [`paper.pdf`](paper.pdf) (26 pages, 11pt, 7 vector figures, 19 references, Appendix A–B), [`paper.tex`](paper.tex), or the Markdown summary in [`paper.md`](paper.md).

## Key Results

- **Exact entropic–geometric characterization (Propositions 1–4 & Corollary 1):**
  - *Variance & Rényi-2 dispersion (Prop. 1):* For any collection of $`m \ge 2`$ non-negative penalties $`\{K_v\}`$ with $`S_F = \sum_v K_v > 0`$, $`E_{\mathrm{sq\_cl}} = S_F^2/m + \sum_v (K_v - \bar{K})^2 = S_F^2 e^{-H_2(p)}`$ and $`-\nabla \ln E_{\mathrm{sq\_cl}} = -\nabla \ln E_{\mathrm{sq\_agg}} + \nabla H_2(p)`$.
  - *Natural-coordinate Gibbs geometry on canonical blocks (Prop. 2):* Under $`\theta_i = \mathrm{arctanh}(h_i)`$, $`p_v(\theta) = e^{v^\top\theta}/Z(\theta)`$, $`H_2(\theta) = 2\ln Z(\theta) - \ln Z(2\theta)`$, $`\theta^\top \nabla_\theta H_2(\theta) \le 0`$ globally, and $`\nabla_h^2 H_2(0) = -2\,\mathrm{Cov}_{\mathrm{Unif}(F)}(v) \preceq 0`$ for *every* canonical block $`F`$.
  - *Origin spectral criterion (Prop. 3 & Cor. 1):* $`E_{\mathrm{sq\_cl}}`$ has a non-degenerate strict origin minimum iff $`s_F = \sum_{v\in F} v = 0`$ and $`\lambda_{\min}(G_F) > m/2`$ (yielding $`\nabla^2 E_{\mathrm{sq\_cl}}(0) = 2^{-k} I_k`$ for $`\mathrm{XOR}_k`$, $`k \ge 3`$), whereas $`E_{\mathrm{sq\_agg}}`$ has $`\nabla^2 E_{\mathrm{sq\_agg}}(0) = 2\cdot 4^{-k}(m(G_F - mI_k) + s_F s_F^\top)`$ (never positive-definite when $`s_F = 0`$, with an explicit reconvergent-DAG composition caveat).
  - *Chi-squared ($`\chi^2`$) regularization & stability transition (Prop. 4):* Along $`\widetilde{E}_\alpha = \alpha S_F^2 + (1-\alpha)m\,E_{\mathrm{sq\_cl}} = S_F^2[1 + (1-\alpha)\chi^2(p \| U_F)]`$, balanced origin minima lose positive definiteness at $`\alpha^* = 2 - m/\lambda_{\min}(G_F)`$.
- **Fused single-pass Triton 3.8 GPU engine:** Achieves a **36.27× speedup** on `square_sz_o0_12` (`26.646 → 0.735 ms/step`) and a **159.51× speedup** on `square_sz_o0_20` (`188.302 → 1.180 ms/step`) relative to our clause-level PyTorch reference on Tesla T4 ($`B = 4{,}096`$), matching gradients to relative error $`1.1\times 10^{-7}`$ – $`2.6\times 10^{-7}`$ across all six policies.
- **Causal mechanism isolation (Session E):**
  - On the **16/30 (NormGD)** and **11/30 (Heun)** EPFL instances with zero observed hits at both $`t = 0`$ and $`t = 5`$ across all formulations — as well as on matched common-failure trajectories with identical initial conditions — $`H_2/\ln m_b`$ diverges sharply by $`t = 5`$, and direct Boolean spin measurements establish three dynamical regimes: *interior stagnation* ($`|z| \approx 0.16`$–$`0.20`$, $`H_{\mathrm{spin}} \approx 0.88`$–$`0.95`$), *premature corner lock-in* ($`|z| \approx 0.91`$–$`0.94`$, $`H_{\mathrm{spin}} \approx 0.09`$–$`0.13`$), and *controlled exploration* ($`|z| \approx 0.79`$–$`0.88`$, $`H_{\mathrm{spin}} \approx 0.19`$–$`0.32`$).
  - Exact stop-gradient ablations ($`\nabla\widetilde{E}_{\alpha,b} = w_b\nabla S_b^2 + S_b^2\nabla w_b`$) show that the direct entropic gradient (`entropic`) is the primary driver under normalized and adaptive optimizers (**50W/0T/0L** across all 50 $`B_4`$ orbits and **28W/2T/0L** on 30 EPFL LUT-6 circuits under NormGD), while acting synergistically with block reweighting under unnormalized Heun (`44.56%` vs. `37.89%`).
- **Optimizer robustness & large-scale EPFL circuits (Sessions D, F, F-fix):**
  - On the 55 standard EPFL instances (Heun), $`\widetilde{E}_{0.90}`$ reaches `36.77%` (`41.50%` on 45 LUT-6) vs. `29.67%` (`32.83%`) for $`E_{\mathrm{sq\_agg}}`$, while gradient-norm-matched `reg_090_gnorm` drops to `24.21%` (showing step-size/scale interaction under unnormalized Heun). Across Adam (`lr=0.05/0.10`, $`T = 120/500`$), Normalized Momentum, and NormGD with exact `check_every = 1` verification (`0/420` monotonicity violations), `entropic` beats `reweight` by `+14.6` to `+19.6 pp` everywhere.
  - Across 14 larger/full EPFL circuits (11 families, 42 runs covering **37 distinct CNFs**, $`d = 45`$ to $`2{,}142`$, up to 66,928 clauses, $`T = 1{,}000`$), `entropic` reaches the highest trajectory hit rate (`36.88% / 37.81%`) and $`\widetilde{E}_{0.90}`$ solves the most runs (**35/42**) and the most distinct formulas (**31/37** vs. **26/37** for $`E_{\mathrm{sq\_agg}}`$ on both NormGD and Adam, uniquely solving 3/3 on the 519-variable barrel shifter `bar_sz_all`), with strictly positive leave-one-family-out gains across all 11 families.
- **Theory-guided spectral-adaptive intervention & matched-random placebo control (Session G):**
  - On `voter_sz_all` ($`d = 2{,}142`$, 1,142 blocks; 3 seeds covering 2 distinct CNFs of a 1,001-input, 1-output majority circuit), Proposition 4 statically identifies **447 blocks** with $`\alpha_b^* > 0.90`$.
  - Setting $`\alpha_b = \max(0.90, \alpha_b^*)`$ cuts violated blocks from `16.42% / 16.60%` (fixed $`\widetilde{E}_{0.90}`$) and `5.02% / 5.45%` (pure $`E_{\mathrm{sq\_agg}}`$) down to **3.77%** (NormGD) and **3.76%** (Adam) — unchanged within `0.05 pp` when deduplicated to the 2 distinct CNFs — beating all 9/9 individual draws of every matched-random control, including `random_matched_disj` (447 non-spectral blocks of matching $`(k_b, m_b)`$, 0% overlap: `15.92% / 16.15%`).

## Repository Structure

| Path | Description |
|---|---|
| `paper.pdf` | Compiled LaTeX PDF of the paper (26 pages, 11pt, 7 vector figures, 19 references, Appendix A–B) |
| `paper.tex` | LaTeX source of the paper |
| `paper.md` | Concise GitHub Flavored Markdown version of the paper |
| `figures/` | V4 vector PDF & PNG figures (`fig1_landscapes`, `fig2_entropy_and_spins`, `fig3_causal_ablation_m2`, `fig4_spectral_transition`, `fig5_epfl_benchmarks`, `fig6_scale_and_optimizers`, `fig7_voter_placebo`) |
| `step0_theorem_verify.py` | CPU numerical verification of Propositions 1–4 (`< 2e-6` FD error) |
| `census_8008_and_equiv.py` | Exhaustive $`B_4`$ census of all 8,008 $`(4,10)`$ predicates + 50/50 brute-force `GeoElim v2` solution-set equivalence |
| `geo_elim.py`, `geo_elim_v2.py` | Frozen bidirectional GF(2) + guarded GateDAG compilers |
| `prereg_exp2_exp3.json` | Frozen pre-specification artifact for Experiments 2 & 3 |
| `colab_session_a_exp1_exp2.py` | Self-contained PyTorch GPU script for precursor wire-collapse (`ModArith16/18`) & 4D controls |
| `colab_session_b_exp3_epfl.py` | Self-contained PyTorch GPU script for the 55 standard EPFL benchmarks |
| `colab_session_c_mechanisms.py` | Self-contained PyTorch GPU script for scale ablations, ERT-off, $`E_\alpha`$, and 50 $`B_4`$ orbits |
| `colab_session_d_v3.py` | Self-contained PyTorch GPU script for fixed-parameter transfer ($`\widetilde{E}_{0.90}`$), NormGD, Heun LR sweeps, and Rényi-2 audit |
| `colab_session_e_causal.py` | Self-contained PyTorch GPU script for early-step/common-failure audits, spin polarization, and stop-gradient causal ablation |
| `colab_session_f_scale_and_opt.py` | Fused Triton 3.8 GPU engine + speedup benchmark, 14 large/full EPFL circuits ($`d \le 2{,}142`$), and controlled synthetic scaling ($`d = 32 \to 256`$) |
| `colab_session_f_fix_and_adaptive.py` | Exact `check_every=1` optimizer/horizon verification (Adam, Momentum, NormGD) + spectral-adaptive $`\alpha_b = \max(0.90, \alpha_b^*)`$ |
| `colab_session_g_voter_placebo.py` | Matched-random placebo control on `voter_sz_all` (447 spectral vs. matched-disjoint / matched-pool / unmatched controls) |
| `analyze_exp4.py`, `analyze_exp5_v3.py`, `analyze_exp6_causal.py`, `analyze_exp7_scale_opt.py` | Statistical verification scripts (paired W/T/L, 6-circuit cluster-bootstrap, LOCO/LOFO, causal & scaling summaries) |
| `generate_figures_v4.py` | Reproduces all 7 V4 publication figures directly from `results/*.json` |
| `results/` | Raw verified JSON outputs and execution logs (`step0`, `census_8008_and_equiv`, `exp1_exp2`, `exp3_epfl`, `exp4_mechanisms`, `exp5_v3`, `exp6_causal`, `exp7_scale_opt`, `exp7b_fix_adapt`, `exp8_voter_placebo`) |

## Quick Verification (CPU, < 10 seconds)

```bash
python3 step0_theorem_verify.py
python3 census_8008_and_equiv.py
python3 analyze_exp5_v3.py
python3 analyze_exp6_causal.py
python3 analyze_exp7_scale_opt.py
python3 generate_figures_v4.py
```

Verify frozen compiler and pre-specification digests:
```bash
shasum -a 256 geo_elim.py geo_elim_v2.py prereg_exp2_exp3.json
```
Expected SHA-256 hashes:
- `geo_elim.py`: `eeb9b7321a2ed52388e2354482c9b09ba0e329ff37bcea5382fd5429a7390371`
- `geo_elim_v2.py`: `96ec61d2dcd70f6867ea362f394d1c342ae511dd548ec56f9bae0d0f3c0b4c86`
- `prereg_exp2_exp3.json`: `93ad4e37ece2e2bdffde769773a8e071b8644bc3fb8f70c0fb4461a2105102a7`
