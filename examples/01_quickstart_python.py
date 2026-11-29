"""01_quickstart_python.py — High-level FLUXXY Python quickstart."""

from __future__ import annotations

import argparse
import sys

import fluxxy


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="FLUXXY quickstart demonstration.")
    parser.add_argument("--model", default="spiro", help="Built-in model name (spiro, spiro_reversible, ecoli_core, tca_toy)")
    parser.add_argument("--method", default="smc", choices=["smc", "mcmc", "fmpe", "flow"], help="Inference backend")
    parser.add_argument("--n-samples", type=int, default=200, help="Posterior draws")
    parser.add_argument("--inspect-only", action="store_true", help="Inspect model & FVA without running simulations")
    args = parser.parse_args(argv)

    print("=== 1. Built-in Models ===")
    print(fluxxy.list_models(as_dataframe=True)[["family", "organism", "tracer"]])

    print(f"\n=== 2. Inspect `{args.model}` ===")
    prob = fluxxy.FluxProblem.from_builtin(args.model)
    for k, v in prob.summary().items():
        print(f"  {k}: {v}")
    print("\nFVA bounds:")
    print(prob.fva().head(8))

    if args.inspect_only:
        print("\n[--inspect-only enabled: exiting cleanly before licensed simulation]")
        return 0

    try:
        truth = prob.sample_prior(n=1)
        x_obs = prob.simulate(truth, n_obs=1)
        res = prob.infer(x_obs.iloc[0], method=args.method, n_samples=args.n_samples)
        print(f"\n=== 3. Posterior Summary ({args.method.upper()}) ===")
        print(res.summary().round(4))
        return 0
    except fluxxy.LicenseError as exc:
        print(f"\n[License Gate] Unlicensed simulation blocked cleanly: {exc}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
