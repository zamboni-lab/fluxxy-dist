# FLUXXY — 13C Metabolic flux analysis, stationary and instationary

Prebuilt **Windows (x86\_64)** binaries for **FLUXXY** (`v1.0.7`), a fast native engine for steady-state and Isotopically Non-Stationary $^{13}\text{C}$-Metabolic Flux Analysis (`INST-MFA`) and Simulation-Based Inference (SBI), distributed with a Python wheel (`cp39-abi3-win_amd64`) and a standalone CLI (`fluxxy.exe`).

**Minimal Python dependencies** — requires only `numpy` and `pandas` (no PyTorch, COBRApy, `libsbml`, or `sbi` required). Supports FluxML Level 1/2/3 import/export (`from_fluxml`, `to_fluxml`), Anna JSON (`from_anna_json`, `to_anna_json`), SBML/COBRApy (`from_sbml`, `from_cobra`), IsoCor TSV / El-MAVEN CSV / MDV tables (`load_isocor_tsv`, `load_elmaven_csv`, `load_mdv_table`), Flux Variability Analysis (`fva`), steady-state and `INST-MFA` simulation (dynamic wash-in, growth dilution, inactive dilution pools, dual `13C × 15N`), thermodynamic priors, multi-start MAP/$\chi^2$ fitting (`fit_map`), exact profile-likelihood 95% CIs (`profile_likelihood`), MCMC, SMC, Flow Matching (`fmpe`), Normalizing Flows (`flow`), sequential SBI (`fit_sequential`), automatic solver selection (`method="auto"`), Bayesian model & condition comparison (`compare_models`, `compare_conditions`), Posterior Predictive Checks (`ppc`), Simulation-Based Calibration (`calibrate`), experimental design (`design`), interactive HTML reports (`plot_inst_fit_html`, `plot_condition_diff_html`, `plot_ppc_html`, `plot_sbc_html`, `plot_pathway_html`), Escher JSON export, and automatic GPU/CPU execution.

---

## Distribution Contents

- **`fluxxy.exe`**: Standalone Windows CLI executable (zero runtime dependencies).
- **`dist/fluxxy-1.0.7-cp39-abi3-win_amd64.whl`**: Binary Python wheel compatible with **Python 3.9–3.14** on 64-bit Windows (requires only `numpy` and `pandas`).
- **`examples/`**: Runnable Python/CLI examples and standard `13CFLUX2` FluxML (`.fml`) networks (`spiro.fml`, `ecoli_model_level_3.fml`).

---

## Installation (Windows)

### 1. Python Package (Wheel)

```powershell
git clone https://github.com/zamboni-lab/fluxxy-dist.git
cd fluxxy-dist
pip install dist\fluxxy-1.0.7-cp39-abi3-win_amd64.whl
```

### 2. Standalone CLI (`fluxxy.exe`)

Run `.\fluxxy.exe` directly from the repository folder (no Python installation required).

---

## Performance Benchmarks

With `--device auto` (default), small interactive runs execute on CPU while large simulation and inference batches automatically offload to available GPUs (`FLUXXY_GPU_INDEX` or `FLUXXY_GPU` can override device selection).

Measured workstation benchmarks (`ecoli_core`, **NVIDIA RTX 6000 Ada Generation** GPU vs 16-core CPU):

| Workload | GPU (`RTX 6000 Ada`) | 16-Core CPU | Speedup |
|---|---:|---:|---|
| Amortized Posterior Sampling (`1,024 draws`) | **`7.54 ms`** | `26.47 ms` | **3.5× faster than CPU** |
| Amortized Posterior Sampling (`16,384 draws`) | **`64.66 ms`** | `392.70 ms` | **6.1× faster than CPU** |
| Multi-Tracer Isotope Simulation (`2 tracers × 8,192 fluxes`) | **`11.62 ms`** | `17.21 ms` | **1.48× faster than CPU** |
| Amortized Model Training (`4,096 simulations × 12 epochs`) | **`151.62 ms`** | `247.87 ms` | **1.63× faster end-to-end** |

---

## Built-in Benchmark Models (`9` Total)

- **Stationary $^{13}\text{C}$-MFA**: `spiro`, `spiro_reversible`, `ecoli_core`, `tca_toy`
- **Dynamic `INST-MFA` (Time-Resolved EMUs + Pool Sizes)**: `linea_inst`, `spirallus_inst`, `synechocystis_inst`, `synechocystis_bayes_inst`, `ecoli_inst`

---

## Licensing

Model, device, and structural inspection (`models`, `info`, `gpu`, FluxML `.fml` parsing, FVA bounds, natural-abundance correction matrices) runs **offline without a license**.

Forward simulation, optimization, profile likelihood, experimental design, and posterior inference (`simulate`, `inst-simulate`, `sample_prior`, `fit_map`, `profile_likelihood`, `infer`, `fit_amortized`, `fit_sequential`, `ppc`, `calibrate`, `design`) require an active `fluxxy.lic` certificate issued by **Zamboni Lab, ETH Zurich**, and fail closed when unlicensed.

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

Pass `--license <PATH>` or place `fluxxy.lic` in the working directory or next to `fluxxy.exe`.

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

# 2. Load FluxML or built-in INST-MFA benchmarks
inst = fluxxy.FluxProblem.from_builtin("synechocystis_bayes_inst")
print(f"INST-MFA: free_dim={inst.free_dim}, pool_dim={inst.pool_dim}")

# 3. Forward simulation, MAP/chi2, PPC, OED & posterior inference (requires active fluxxy.lic)
truth_flux = prob.sample_prior(n=1, device="auto")
x_obs = prob.simulate(truth_flux, n_obs=1, device="auto").iloc[0]

# Handle missing MS channels cleanly via NaN
x_obs_masked = x_obs.copy()
x_obs_masked.iloc[0] = np.nan

# Multi-start MAP optimization & goodness-of-fit chi2 p-value
map_est = prob.fit_map(x_obs_masked, n_starts=6)
print(f"MAP SSR={map_est['ssr']:.3f}, p={map_est['chi2_p_value']:.4f}")

# Choose among "smc", "mcmc", "fmpe", or "flow" (use_spline)
result = prob.infer(x_obs_masked, method="mcmc", n_samples=400, warm_start=True, device="auto")
print(result.summary())
print(result.diagnostics)
print(result.posterior_predictive(prob, x_obs_masked)["summary"])

# Train an amortized estimator ensemble with masking dropout, SBC calibration & OOD gating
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
  info             Inspect stoichiometry, dimensionality, and FVA bounds for models, .fml, or .json (unlicensed)
  gpu              Inspect active & enumerated compute devices (unlicensed)
  simulate         Simulate fluxes and multi-tracer MDVs/timecourses from model, .fml, or .json (licensed)
  inst-simulate    Simulate time-resolved INST-MFA isotopologue trajectories (licensed)
  map              Fit deterministic multi-start MAP/chi2 fluxes & CIs (licensed)
  profile          Compute exact constrained profile-likelihood 95% CIs for fluxes & pools (licensed)
  infer            Infer posterior fluxes via auto, smc, mcmc, fmpe, or flow (licensed)
  train            Train and save an amortized .fxm estimator ensemble (fmpe or flow) (licensed)
  infer-amortized  Run instant posterior inference + OOD gating from a saved .fxm file (licensed)
  ppc              Run Posterior Predictive Check (PPC) and flag outlying fragments (licensed)
  calibrate        Run Simulation-Based Calibration (SBC) on a trained .fxm file (licensed)
  design           Rank candidate tracers, blends, or INST timepoints by information optimality (licensed)
  activate         Claim and save a one-time token into fluxxy.lic
  deactivate       Remove local license certificate file(s) [alias: reset]
  status           Inspect license state and daily quota usage

Global Options:
  --device <auto|gpu|cpu>  Compute backend selection (default: auto)
  --threads <N>            Cap CPU worker threads
  --config <CFG>           Select <configuration name="..."> in FluxML or tracer/measurement in Anna JSON
  --license <PATH>         Override fluxxy.lic certificate path
```

Key options across `simulate` / `map` / `profile` / `infer` / `train` / `ppc`:
- `--dilution-pools`: estimate per-metabolite metabolically inactive dilution fractions in `INST-MFA`.
- `--thermo <JSON>`: apply thermodynamic Gibbs free-energy priors.
- `--rounds <N>`: multi-round sequential refinement for neural inference (`infer --rounds 3`).
- `--stddev <JSON>`: override per-channel observation standard deviations (`NaN` entries in `--data` are masked automatically).
- `--warm-start`: warm-start MCMC/SMC sampling from deterministic MAP optimization.
- `--mask-dropout <FLOAT>` & `--patience <INT>`: random channel-masking dropout & validation early stopping for amortized training.
- `--spline`: enable spline coupling layers (`--method flow`).
- `--already-na-corrected`, `--conditional-labeled`, `--m0-dilution-min <FLOAT>`, `--n-ensemble <INT>`.

See [examples/04_cli_workflow.ps1](examples/04_cli_workflow.ps1) and [examples/](examples/) for end-to-end demonstrations.

---

## Scientific References

1. **Elementary Metabolite Units (EMU)**: Antoniewicz, M. R., Kelleher, J. K., & Stephanopoulos, G. (2007). *Elementary metabolite units (EMU): a novel framework for modeling isotopic distributions.* Metabolic Engineering, 9(1), 68–86.
2. **Exchange Flux Parametrization**: Wiechert, W., & de Graaf, A. A. (1997). *Bidirectional reaction steps in metabolic networks: I. Modeling and simulation of carbon isotope labeling experiments.* Biotechnology and Bioengineering, 55(1), 101–117.
3. **13CFLUX2 & FluxML Specification**: Weitzel, M., Nöh, K., Dalman, T., Niedenführ, S., Stute, B., & Wiechert, W. (2013). *13CFLUX2—high-performance software suite for $^{13}\text{C}$-metabolic flux analysis.* Bioinformatics, 29(1), 143–145.
4. **`INST-MFA` Formulations & Benchmarks**: Nöh, K., Gronke, K., Luo, B., & Wiechert, W. (2007). *J. Biotechnol.*; Young, J. D., Shastri, A. A., Stephanopoulos, G., & Morgan, J. A. (2011). *Mol. Syst. Biol.* 7, 466; Stratmann, A., Beyß, M., Theorell, A., Wiechert, W., & Nöh, K. (2025). *Bioinformatics*.
5. **Rounded Polytope Sampling & Bayesian MFA**: Theorell, A., Leweke, S., Wiechert, W., & Nöh, K. (2017). *Biotechnology and Bioengineering*; Haraldsdóttir, H. S., et al. (2017). *CHRR*.
6. **Natural Isotope Abundance Correction**: Millard, P., et al. (2012/2019); NIST Atomic Weights and Isotopic Compositions.
7. **Simulation-Based Inference & Flow Matching**: Papamakarios, G., et al. (2021) *JMLR*; Dinh, L., et al. (2017) *Real NVP*; Durkan, C., et al. (2019) *Neural Spline Flows*; Lipman, Y., et al. (2023) *Flow Matching*; Wildberger, J., et al. (2023) *FMPE*.

---

## License

Non-commercial testing, evaluation, and academic research only. See [LICENSE](LICENSE).
