# FLUXXY (`fluxxy`) — Pure-Rust $^{13}\text{C}$-Metabolic Flux Analysis & Simulation-Based Inference

Prebuilt **Windows (x86\_64)** binaries for **FLUXXY** (`v1.0.0`), a pure-Rust engine for Elementary Metabolite Unit (EMU) $^{13}\text{C}$-MFA and Simulation-Based Inference (SBI) with a thin ABI3 Python wrapper (`cp39-abi3-win_amd64`) and standalone CLI (`fluxxy.exe`).

**Zero heavy Python ML dependencies** — all FluxML parsing, linear programming (FVA), polytope ellipsoid rounding, multi-threaded EMU cascades, NIST natural isotope correction, Hit-and-Run MCMC, adaptive SMC, `PolytopeBijector`, Optimal-Transport Flow Matching (`FMPE`), and Conditional Coupling Normalizing Flows (`Flow`) execute natively in multi-threaded Rust.

---

## Distribution Contents

- **`fluxxy.exe`**: Standalone hardened Windows CLI executable (zero runtime dependencies).
- **`dist/fluxxy-1.0.0-cp39-abi3-win_amd64.whl`**: Binary ABI3 Python wheel compatible with **Python 3.9–3.14** on 64-bit Windows (requires only `numpy` and `pandas`).
- **`examples/`**: Runnable Python/CLI examples and standard `13CFLUX2` FluxML (`.fml`) networks (`spiro.fml`, `ecoli_model_level_3.fml`).

---

## Installation (Windows)

### 1. Python Package (Wheel)

```powershell
git clone https://github.com/zamboni-lab/fluxxy-dist.git
cd fluxxy-dist
pip install dist\fluxxy-1.0.0-cp39-abi3-win_amd64.whl
```

### 2. Standalone CLI (`fluxxy.exe`)

Run `.\fluxxy.exe` directly from the repository folder (no Python installation required).

---

## Licensing (`zamboni-licensing`)

Structural model inspection (`models`, `info`, FluxML `.fml` parsing, LP Flux Variability Analysis, NIST correction matrices, coordinate transforms) runs **offline without a license**.

Forward simulation and posterior inference (`simulate`, `sample_prior`, `infer`, `fit_amortized`) require an active `fluxxy.lic` certificate issued by **Zamboni Lab, ETH Zurich** (`zamboni-licensing`) and fail closed when unlicensed (exit code `77` in CLI / `fluxxy.LicenseError` in Python).

### Activate, Check Status, or Deactivate

```powershell
# Standalone CLI:
.\fluxxy.exe activate <host:port>/<64-hex-secret>
.\fluxxy.exe status
.\fluxxy.exe deactivate   # alias: reset

# Python module CLI:
python -m fluxxy activate <host:port>/<64-hex-secret>
python -m fluxxy status
python -m fluxxy deactivate
```

Certificate discovery order: `--license` -> `set_license_path(...)` -> `FLUXXY_LICENSE_FILE` env var -> `./fluxxy.lic` -> `<exe_dir>/fluxxy.lic`.

---

## Python Quickstart

```python
import fluxxy

# 1. Discover built-in models & inspect FVA bounds (works offline/unlicensed)
print(fluxxy.list_models(as_dataframe=True)[["family", "organism", "tracer"]])
prob = fluxxy.FluxProblem.from_builtin("spiro")
print(prob.summary())
print(prob.fva())

# 2. Load a 13CFLUX2 FluxML (.fml) file natively in Rust
ecoli = fluxxy.FluxProblem.from_fluxml("examples/ecoli_model_level_3.fml")
print(f"E. coli FML: free_dim={ecoli.free_dim} (net={ecoli.net_dim}, xch={ecoli.xch_dim})")

# 3. Forward simulation & posterior inference (requires active fluxxy.lic)
truth_flux = prob.sample_prior(n=1)
x_obs = prob.simulate(truth_flux, n_obs=1)

# Choose among "smc", "mcmc", "fmpe" (OT Flow Matching), or "flow" (Coupling Flow)
result = prob.infer(x_obs.iloc[0], method="smc", n_samples=400)
print(result.summary())

# Or train an amortized Flow Matching estimator once and reuse across cohorts
estimator = prob.fit_amortized(method="fmpe", num_simulations=800, epochs=30)
cohort_res = estimator.infer(x_obs.iloc[0], n_samples=1000)
```

---

## Standalone CLI Reference (`fluxxy.exe`)

```text
Usage: fluxxy.exe [OPTIONS] <COMMAND>

Commands:
  models           List built-in 13C-MFA models (unlicensed)
  info             Inspect stoichiometry, dimensionality, and FVA bounds (unlicensed)
  simulate         Simulate fluxes and multi-tracer MDVs from model, .fml, or .json (licensed)
  infer            Infer posterior fluxes via smc, mcmc, fmpe, or flow (licensed)
  train            Train and save an amortized .fxm estimator (fmpe or flow) (licensed)
  infer-amortized  Run instant posterior inference from a saved .fxm file (licensed)
  activate         Claim and save a one-time token into fluxxy.lic
  deactivate       Remove local license certificate file(s) [alias: reset]
  status           Inspect license state and daily quota usage
```

See [examples/04_cli_workflow.ps1](examples/04_cli_workflow.ps1) and [examples/](examples/) for end-to-end demonstrations.

---

## Mathematical Highlights

1. **Pure-Rust Polytope & Coordinate Geometry**: Stoichiometric equality reduction ($S v = 0$), exact `microlp` FVA bounds, Chebyshev interior centering, symmetric-eigen orthonormal null-space projection, and analytic-center Dikin ellipsoid rounding ($G r \le h$).
2. **Work-Stealing EMU Cascade**: Parallel `rayon` weight-decoupled linear solves $A_w(v) X_w = B_w(v) Y_w$ with stack-allocated convolutions and Wiechert exchange coordinates $\rho_j \in [\rho_{\min}, \rho_{\max}]$.
3. **100% Polytope-Compliant Normalizing Flows & Flow Matching (`PolytopeBijector`)**: Radial Minkowski-gauge diffeomorphism $\psi(r) = \frac{\operatorname{arctanh}(s(r))}{s(r)} r$ ($s(r) = \max_i (Gr)_i / h_i \in [0, 1)$) with closed-form $O(K)$ log-det-Jacobian mapping the rounded flux polytope bijectively to $\mathbb{R}^K$, eliminating rejection waste.

---

## Scientific References

1. **Elementary Metabolite Units (EMU)**: Antoniewicz, M. R., Kelleher, J. K., & Stephanopoulos, G. (2007). *Elementary metabolite units (EMU): a novel framework for modeling isotopic distributions.* Metabolic Engineering, 9(1), 68–86.
2. **Exchange Flux Coordinate Parametrization**: Wiechert, W., & de Graaf, A. A. (1997). *Bidirectional reaction steps in metabolic networks: I. Modeling and simulation of carbon isotope labeling experiments.* Biotechnology and Bioengineering, 55(1), 101–117.
3. **13CFLUX2 & FluxML Specification**: Weitzel, M., Nöh, K., Dalman, T., Niedenführ, S., Stute, B., & Wiechert, W. (2013). *13CFLUX2—high-performance software suite for $^{13}\text{C}$-metabolic flux analysis.* Bioinformatics, 29(1), 143–145.
4. **Rounded Polytope Sampling (PolyRound / SBMFI Foundations)**: Theorell, A., Leweke, S., Wiechert, W., & Nöh, K. (2017). *To be certain about the uncertainty: Bayesian statistics for 13C metabolic flux analysis.* Biotechnology and Bioengineering; Haraldsdóttir et al. (2017) *CHRR*; Backenköhler et al. / Zamboni Lab.
5. **Natural Isotope Abundance Correction**: Millard, P., et al. (2012/2019); NIST Atomic Weights and Isotopic Compositions.
6. **Simulation-Based Inference & Flow Matching**:
   - Papamakarios, G., Nalisnick, E., Jimenez Rezende, D., Mohamed, S., & Lakshminarayanan, B. (2021). *Normalizing Flows for Probabilistic Modeling and Inference.* JMLR, 22(57), 1–64.
   - Dinh, L., Sohl-Dickstein, J., & Bengio, S. (2017). *Density estimation using Real NVP.* ICLR.
   - Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). *Flow Matching for Generative Modeling.* ICLR.
   - Wildberger, J., Dax, M., Buchholz, S., Green, S., Macke, J. H., & Schölkopf, B. (2023). *Flow Matching for Scalable Simulation-Based Inference.* NeurIPS.

---

## License

Non-commercial testing, evaluation, and academic research only. See [LICENSE](LICENSE).
