# 04_cli_workflow.ps1 — Standalone FLUXXY Windows CLI workflow
$ErrorActionPreference = "Stop"

Write-Output "=== 1. List built-in models (unlicensed safe) ==="
.\fluxxy.exe models

Write-Output "`n=== 2. Inspect GPU compute device & Spirallus / E. coli FluxML models (unlicensed safe) ==="
.\fluxxy.exe gpu
.\fluxxy.exe info spiro
.\fluxxy.exe info .\examples\ecoli_model_level_3.fml

Write-Output "`n=== 3. Check current license status ==="
.\fluxxy.exe status

Write-Output "`n=== 4. Licensed workflow (activate once with: .\fluxxy.exe activate <host:port>/<64-hex-secret>) ==="
# .\fluxxy.exe simulate spiro --n-samples 8 --n-obs 1 -o sim_out.json
# .\fluxxy.exe infer spiro --method smc --n-samples 256 -o infer_out.json
# .\fluxxy.exe train ecoli_core --method fmpe --num-sims 800 --epochs 30 --n-ensemble 3 -o ecoli_fmpe.fxm
