# FLUXXY (`fluxxy`) — Pure-Rust $^{13}\text{C}$ / INST-MFA & GPU Simulation-Based Inference

Prebuilt **Windows (x86\_64)** binaries for **FLUXXY** (`v1.0.3`), a pure-Rust engine for steady-state and Isotopically Non-Stationary $^{13}\text{C}$-Metabolic Flux Analysis (`INST-MFA`) and Simulation-Based Inference (SBI), distributed with a thin ABI3 Python wheel (`cp39-abi3-win_amd64`) and a standalone CLI (`fluxxy.exe`).

**Zero heavy Python ML dependencies** — FluxML Level 1/2/3 parsing (including symmetric pool scrambling, `<msms>`, `<fluxmeasurement>`, `<poolsizemeasurement>`, lumped co-eluting pools, and `13C`/`15N`/`2H` natural abundances), parallel `microlp` LP FVA, polytope ellipsoid rounding, Tarjan SCC block-triangular EMU cascades, stiff L-stable `SDIRK3(2)` `INST-MFA` ODE-EMU integration, Hit-and-Run MCMC, adaptive SMC, `PolytopeBijector`, multi-start MAP/$\chi^2$ fitting, Optimal-Transport Flow Matching (`FMPE`), Rational-Quadratic Spline Normalizing Flows (`Flow`), Posterior Predictive Checks (`PPC`), Simulation-Based Calibration (`SBC`), Fisher Information tracer experimental design (`OED`), and pure-Rust **WebGPU (`wgpu` Vulkan/DX12)** GPU compute kernels all execute natively in Rust.

---

## Distribution Contents

- **`fluxxy.exe`**: Standalone hardened Windows CLI executable (zero runtime dependencies).
- **`dist/fluxxy-1.0.3-cp39-abi3-win_amd64.whl`**: Binary ABI3 Python wheel compatible with **Python 3.9–3.14** on 64-bit Windows (requires only `numpy` and `pandas`).
- **`examples/`**: Runnable Python/CLI examples and standard `13CFLUX2` FluxML (`.fml`) networks (`spiro.fml`, `ecoli_model_level_3.fml`).

---

## Installation (Windows)

### 1. Python Package (Wheel)

```powershell
git clone https://github.com/zamboni-lab/fluxxy-dist.git
cd fluxxy-dist
pip install dist\fluxxy-1.0.3-cp39-abi3-win_amd64.whl
```

### 2. Standalone CLI (`fluxxy.exe`)

Run `.\fluxxy.exe` directly from the repository folder (no Python installation required).

---

## GPU Performance (`wgpu` Vulkan / DX12)

FLUXXY automatically enumerates hardware adapters, selects flagship GPUs cleanly (`FLUXXY_GPU_INDEX` or `FLUXXY_GPU="6000"` can override selection), caches static network topologies/weights in VRAM, and executes coalesced shared-memory `16×16` tiled SGEMM kernels + resident-VRAM training.

Measured release workstation benchmarks (`ecoli_core`, **NVIDIA RTX 6000 Ada Generation** Vulkan vs 16-core LTO Rust CPU):

| Kernel / Workload | GPU (`RTX 6000 Ada`) | Rust LTO CPU | Speedup |
|---|---:|---:|---|
| FMPE RK4 ODE (`1,024 draws`) | **`7.54 ms`** | `26.47 ms` | **3.5× faster than CPU** |
| FMPE RK4 ODE (`16,384 draws`) | **`64.66 ms`** | `392.70 ms` | **6.1× faster than CPU** |
| EMU Cascade (`2 tracers × 8,192 fluxes`) | **`11.62 ms`** | `17.21 ms` | **1.48× faster than CPU** |
| FMPE End-to-End Train (`4,096 sims × 12 epochs, bs=256`) | **`151.62 ms`** | `247.87 ms` | **1.63× faster end-to-end** |

With `--device auto` (default), small runs execute directly in CPU L1 cache (`< 1 ms`) while large batches automatically offload to GPU.

---

## Built-in Benchmark Models (`9` Total)

- **Stationary $^{13}\text{C}$-MFA**: `spiro`, `spiro_reversible`, `ecoli_core`, `tca_toy`
- **Dynamic `INST-MFA` (`SDIRK3(2)` ODE-EMUs + Pool Sizes)**: `linea_inst`, `spirallus_inst`, `synechocystis_inst`, `synechocystis_bayes_inst`, `ecoli_inst`

---

## Licensing (`zamboni-licensing`)

Structural model inspection (`models`, `info`, `gpu`, FluxML `.fml` parsing, LP Flux Variability Analysis, NIST correction matrices, coordinate transforms) runs **offline without a license**.

Forward simulation, optimization, experimental design, and posterior inference (`simulate`, `inst-simulate`, `sample_prior`, `fit_map`, `infer`, `fit_amortized`, `ppc`, `calibrate`, `design`) require an active `fluxxy.lic` certificate issued by **Zamboni Lab, ETH Zurich** and fail closed when unlicensed (exit code `77` in CLI / `fluxxy.LicenseError` in Python).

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
import numpy as np
import fluxxy

# 1. Discover built-in models, GPU adapter, & inspect FVA bounds (offline/unlicensed)
print(fluxxy.gpu_info())
print(fluxxy.list_models(as_dataframe=True)[["family", "organism", "tracer"]])

prob = fluxxy.FluxProblem.from_builtin("ecoli_core")
print(prob.summary())
print(prob.fva())

# 2. Load multi-configuration FluxML or INST-MFA benchmarks natively in Rust
inst = fluxxy.FluxProblem.from_builtin("synechocystis_bayes_inst")
print(f"INST-MFA: free_dim={inst.free_dim}, pool_dim={inst.pool_dim}")

# 3. Forward simulation, MAP/chi2, PPC, OED & posterior inference (requires active fluxxy.lic)
truth_flux = prob.sample_prior(n=1, device="auto")
x_obs = prob.simulate(truth_flux, n_obs=1, device="auto").iloc[0]

# Handle missing MS channels cleanly via NaN
x_obs_masked = x_obs.copy()
x_obs_masked.iloc[0] = np.nan

# Multi-start Levenberg-Marquardt MAP optimization & goodness-of-fit chi2 p-value
map_est = prob.fit_map(x_obs_masked, n_starts=6)
print(f"MAP SSR={map_est['ssr']:.3f}, p={map_est['chi2_p_value']:.4f}")

# Choose among "smc" (marginal log_evidence), "mcmc" (split-Rhat/ESS, warm_start), "fmpe", or "flow" (use_spline)
result = prob.infer(x_obs_masked, method="mcmc", n_samples=400, warm_start=True, device="auto")
print(result.summary())
print(result.diagnostics)
print(result.posterior_predictive(prob, x_obs_masked)["summary"])

# Train an amortized SWA ensemble with masking dropout, SBC calibration & OOD gating
estimator = prob.fit_amortized(
    method="fmpe",
    num_simulations=4096,
    epochs=20,
    batch_size=256,
    n_ensemble=3,
    mask_dropout_prob=0.1,
    patience=8,
    device="auto",
)
print(estimator.calibrate(prob, n_trials=24, n_samples=150)["summary"])
cohort_res = estimator.infer(x_obs_masked, n_samples=1000, strict_ood=False, device="auto")
```

---

## Standalone CLI Reference (`fluxxy.exe`)

```text
Usage: fluxxy.exe [OPTIONS] <COMMAND>

Commands:
  models           List built-in 13C-MFA & INST-MFA models (unlicensed)
  info             Inspect stoichiometry, dimensionality, and FVA bounds (unlicensed)
  gpu              Inspect active & enumerated WebGPU compute devices (unlicensed)
  simulate         Simulate fluxes and multi-tracer MDVs/timecourses from model, .fml, or .json (licensed)
  inst-simulate    Simulate stiff SDIRK3(2) INST-MFA isotopologue trajectories (licensed)
  map              Fit deterministic multi-start Levenberg-Marquardt MAP/chi2 fluxes (licensed)
  infer            Infer posterior fluxes via smc, mcmc, fmpe, or flow (licensed)
  train            Train and save an amortized .fxm estimator ensemble (fmpe or flow) (licensed)
  infer-amortized  Run instant posterior inference + OOD gating from a saved .fxm file (licensed)
  ppc              Run Posterior Predictive Check (PPC) and flag outlying fragments (licensed)
  calibrate        Run Simulation-Based Calibration (SBC) on a trained .fxm file (licensed)
  design           Rank candidate tracers via Fisher Information D/A-optimality (licensed)
  activate         Claim and save a one-time token into fluxxy.lic
  deactivate       Remove local license certificate file(s) [alias: reset]
  status           Inspect license state and daily quota usage

Global Options:
  --device <auto|gpu|cpu>  Compute backend selection (default: auto)
  --threads <N>            Cap CPU worker threads
  --config <CFG>           Select <configuration name="..."> in FluxML
  --license <PATH>         Override fluxxy.lic certificate path
```

Key options across `simulate` / `map` / `infer` / `train` / `ppc`:
- `--stddev <JSON>`: override per-channel observation standard deviations (`NaN` entries in `--data` are masked automatically).
- `--warm-start`: warm-start MCMC chains from deterministic MAP optimization.
- `--mask-dropout <FLOAT>` & `--patience <INT>`: random channel-masking dropout & validation early stopping for amortized training.
- `--spline`: enable Rational-Quadratic Spline coupling layers (`--method flow`).
- `--already-na-corrected`, `--conditional-labeled`, `--m0-dilution-min <FLOAT>`, `--n-ensemble <INT>`.

See [examples/04_cli_workflow.ps1](examples/04_cli_workflow.ps1) and [examples/](examples/) for end-to-end demonstrations.

---

## Mathematical Highlights

1. **Pure-Rust Polytope & Coordinate Geometry**: Stoichiometric equality reduction ($S v = 0$), parallel `microlp` FVA bounds, Chebyshev interior centering, symmetric-eigen orthonormal null-space projection, and analytic-center Dikin ellipsoid rounding ($G r \le h$).
2. **Tarjan SCC EMU Cascade, Stiff `INST-MFA` & WebGPU Kernels**: Tarjan strongly connected component partitioning reorders each EMU weight level $A_w(v) X_w = B_w(v) Y_w$ into block lower-triangular form with multi-tracer LU reuse and zero-allocation scratch; non-stationary models integrate $C_w \frac{dX_w}{dt} = -A_w X_w + B_w Y_w(t)$ with Alexander's L-stable `SDIRK3(2)` solver across dynamic and $c_m=0$ DAE pools. Large-batch polytope sampling, EMU cascades, FMPE RK4 ODE integration, and resident-VRAM FMPE training dispatch to WebGPU (`wgpu`).
3. **100% Polytope-Compliant Flows, MAP, PPC, SBC & OED**: `PolytopeBijector` maps rounded polytopes and log-pools bijectively to $\mathbb{R}^D$ with closed-form $O(D)$ log-det-Jacobian, powering deterministic MAP/$\chi^2$, split-$\hat{R}$ MCMC, marginal-evidence SMC, SWA-ensembled FMPE / RQS spline flows, OOD gating, PPC, SBC, and Fisher Information tracer design.

---

## Scientific References

1. **Elementary Metabolite Units (EMU)**: Antoniewicz, M. R., Kelleher, J. K., & Stephanopoulos, G. (2007). *Elementary metabolite units (EMU): a novel framework for modeling isotopic distributions.* Metabolic Engineering, 9(1), 68–86.
2. **Exchange Flux Coordinate Parametrization**: Wiechert, W., & de Graaf, A. A. (1997). *Bidirectional reaction steps in metabolic networks: I. Modeling and simulation of carbon isotope labeling experiments.* Biotechnology and Bioengineering, 55(1), 101–117.
3. **13CFLUX2 & FluxML Specification**: Weitzel, M., Nöh, K., Dalman, T., Niedenführ, S., Stute, B., & Wiechert, W. (2013). *13CFLUX2—high-performance software suite for $^{13}\text{C}$-metabolic flux analysis.* Bioinformatics, 29(1), 143–145.
4. **`INST-MFA` Benchmarks & Stiff DAE Formulation**: Nöh, K., Gronke, K., Luo, B., & Wiechert, W. (2007). *J. Biotechnol.*; Young, J. D., Shastri, A. A., Stephanopoulos, G., & Morgan, J. A. (2011). *Mol. Syst. Biol.* 7, 466; Stratmann, A., Beyß, M., Theorell, A., Wiechert, W., & Nöh, K. (2025). *Bioinformatics*.
5. **Rounded Polytope Sampling & Bayesian MFA**: Theorell, A., Leweke, S., Wiechert, W., & Nöh, K. (2017). *Biotechnology and Bioengineering*; Haraldsdóttir, H. S., et al. (2017). *CHRR*.
6. **Natural Isotope Abundance Correction**: Millard, P., et al. (2012/2019); NIST Atomic Weights and Isotopic Compositions.
7. **Simulation-Based Inference & Flow Matching**: Papamakarios, G., et al. (2021) *JMLR*; Dinh, L., et al. (2017) *Real NVP*; Durkan, C., et al. (2019) *Neural Spline Flows*; Lipman, Y., et al. (2023) *Flow Matching*; Wildberger, J., et al. (2023) *FMPE*.

---

## License

Non-commercial testing, evaluation, and academic research only. See [LICENSE](LICENSE).
