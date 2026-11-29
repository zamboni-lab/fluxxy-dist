# FLUXXY (`fluxxy`) — Pure-Rust $^{13}\text{C}$-Metabolic Flux Analysis & Simulation-Based Inference

Prebuilt **Windows (x86\_64)** binaries for **FLUXXY** (`v1.0.1`), a pure-Rust engine for Elementary Metabolite Unit (EMU) $^{13}\text{C}$-MFA and Simulation-Based Inference (SBI) with a thin ABI3 Python wrapper (`cp39-abi3-win_amd64`) and standalone CLI (`fluxxy.exe`).

**Zero heavy Python ML dependencies** — all FluxML parsing (including symmetric pool scrambling), linear programming (FVA), polytope ellipsoid rounding, Tarjan SCC block-triangular multi-threaded EMU cascades with multi-tracer LU reuse, NIST natural isotope correction, Hit-and-Run MCMC, adaptive SMC, `PolytopeBijector`, Optimal-Transport Flow Matching (`FMPE`), Conditional Coupling Normalizing Flows (`Flow`), and optional pure-Rust **WebGPU (`wgpu` Vulkan/DX12)** GPU compute kernels execute natively in Rust.

---

## Distribution Contents

- **`fluxxy.exe`**: Standalone hardened Windows CLI executable (zero runtime dependencies).
- **`dist/fluxxy-1.0.1-cp39-abi3-win_amd64.whl`**: Binary ABI3 Python wheel compatible with **Python 3.9–3.14** on 64-bit Windows (requires only `numpy` and `pandas`).
- **`examples/`**: Runnable Python/CLI examples and standard `13CFLUX2` FluxML (`.fml`) networks (`spiro.fml`, `ecoli_model_level_3.fml`).

---

## Installation (Windows)

### 1. Python Package (Wheel)

```powershell
git clone https://github.com/zamboni-lab/fluxxy-dist.git
cd fluxxy-dist
pip install dist\fluxxy-1.0.1-cp39-abi3-win_amd64.whl
```

### 2. Standalone CLI (`fluxxy.exe`)

Run `.\fluxxy.exe` directly from the repository folder (no Python installation required).

---

## Licensing (`zamboni-licensing`)

Structural model inspection (`models`, `info`, `gpu`, FluxML `.fml` parsing, LP Flux Variability Analysis, NIST correction matrices, coordinate transforms) runs **offline without a license**.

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

# 1. Discover built-in models, GPU adapter, & inspect FVA bounds (works offline/unlicensed)
print(fluxxy.gpu_info())
print(fluxxy.list_models(as_dataframe=True)[["family", "organism", "tracer"]])
prob = fluxxy.FluxProblem.from_builtin(
    "spiro",
    already_na_corrected=False,
    conditional_labeled=False,
)
print(prob.summary())
print(prob.fva())

# 2. Load a 13CFLUX2 FluxML (.fml) file natively in Rust
ecoli = fluxxy.FluxProblem.from_fluxml("examples/ecoli_model_level_3.fml")
print(f"E. coli FML: free_dim={ecoli.free_dim} (net={ecoli.net_dim}, xch={ecoli.xch_dim})")

# 3. Forward simulation & posterior inference (requires active fluxxy.lic)
truth_flux = prob.sample_prior(n=1, device="auto")
x_obs = prob.simulate(truth_flux, n_obs=1, m0_dilution_min=None, device="auto")

# Choose among "smc", "mcmc", "fmpe" (OT Flow Matching), or "flow" (Coupling Flow)
result = prob.infer(x_obs.iloc[0], method="smc", n_samples=400, device="auto")
print(result.summary())

# Train a multi-seed amortized Flow Matching ensemble with OOD gating & reuse across cohorts
estimator = prob.fit_amortized(
    method="fmpe",
    num_simulations=800,
    epochs=30,
    n_ensemble=3,
    device="auto",
)
ood = estimator.check_ood(x_obs.iloc[0])
cohort_res = estimator.infer(x_obs.iloc[0], n_samples=1000, strict_ood=False, device="auto")
```

---

## Standalone CLI Reference (`fluxxy.exe`)

```text
Usage: fluxxy.exe [OPTIONS] <COMMAND>

Commands:
  models           List built-in 13C-MFA models (unlicensed)
  info             Inspect stoichiometry, dimensionality, and FVA bounds (unlicensed)
  gpu              Inspect active WebGPU compute device & backend limits (unlicensed)
  simulate         Simulate fluxes and multi-tracer MDVs from model, .fml, or .json (licensed)
  infer            Infer posterior fluxes via smc, mcmc, fmpe, or flow (licensed)
  train            Train and save an amortized .fxm estimator ensemble (fmpe or flow) (licensed)
  infer-amortized  Run instant posterior inference + OOD gating from a saved .fxm file (licensed)
  activate         Claim and save a one-time token into fluxxy.lic
  deactivate       Remove local license certificate file(s) [alias: reset]
  status           Inspect license state and daily quota usage

Global Options:
  --device <auto|gpu|cpu>  Compute backend selection (default: auto)
  --license <PATH>         Override fluxxy.lic certificate path
```

Key options across `simulate` / `infer` / `train`:
- `--already-na-corrected`: skip natural $^{13}\text{C}$ correction when MDV inputs are pre-corrected.
- `--conditional-labeled`: normalize $M+0 \to 0$ and rescale labeled isotopologue fractions to sum to $1$.
- `--m0-dilution-min <FLOAT>`: augment synthetic training/simulation MDVs with $M+0$ turnover dilution.
- `--n-ensemble <INT>`: train multi-seed ensemble estimators with terminal SWA (`train`, default `3`).

See [examples/04_cli_workflow.ps1](examples/04_cli_workflow.ps1) and [examples/](examples/) for end-to-end demonstrations.

---

## Mathematical Highlights

1. **Pure-Rust Polytope & Coordinate Geometry**: Stoichiometric equality reduction ($S v = 0$), exact `microlp` FVA bounds, Chebyshev interior centering, symmetric-eigen orthonormal null-space projection, and analytic-center Dikin ellipsoid rounding ($G r \le h$).
2. **Tarjan SCC EMU Cascade & GPU Offload**: Tarjan strongly connected component partitioning reorders each EMU weight level $A_w(v) X_w = B_w(v) Y_w$ into block lower-triangular form with sparse $B \cdot Y$ evaluation, zero-allocation scratch workspaces, multi-tracer LU reuse, stack-allocated convolutions, and Wiechert exchange coordinates $\rho_j \in [\rho_{\min}, \rho_{\max}]$. Heavy polytope Coordinate Hit-and-Run sampling, batch EMU cascades, and FMPE RK4 ODE integration also support pure-Rust WebGPU (`wgpu`) dispatch via `--device gpu`.
3. **100% Polytope-Compliant Normalizing Flows, Ensembles & OOD Gating (`PolytopeBijector`)**: Radial Minkowski-gauge diffeomorphism $\psi(r) = \frac{\operatorname{arctanh}(s(r))}{s(r)} r$ ($s(r) = \max_i (Gr)_i / h_i \in [0, 1)$) with closed-form $O(K)$ log-det-Jacobian mapping the rounded flux polytope bijectively to $\mathbb{R}^K$, trained with dynamic per-epoch noise/dilution augmentation, multi-seed SWA ensembles, and 1D-quantile + multivariate 1-NN out-of-distribution checks (`check_ood` / `strict_ood`).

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
