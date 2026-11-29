"""03_amortized_flow_matching.py — Train a pure-Rust OT Flow Matching estimator once and reuse."""

from __future__ import annotations

import argparse
import sys
import time

import fluxxy


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="FLUXXY pure-Rust amortized Flow Matching demo.")
    parser.add_argument("--method", default="fmpe", choices=["fmpe", "flow"], help="Neural SBI method")
    parser.add_argument("--num-sims", type=int, default=600, help="Prior simulations for training")
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs")
    parser.add_argument("--n-cohort", type=int, default=5, help="Cohort size for batch inference")
    parser.add_argument("--inspect-only", action="store_true", help="Inspect setup without training")
    args = parser.parse_args(argv)

    prob = fluxxy.FluxProblem.from_builtin("ecoli_core")
    print(f"Model: {prob} (data_dim={len(prob.data_ids)}, tracers={prob.tracer_ids})")

    if args.inspect_only:
        print("[--inspect-only enabled: exiting before licensed training]")
        return 0

    try:
        t0 = time.perf_counter()
        est = prob.fit_amortized(method=args.method, num_simulations=args.num_sims, epochs=args.epochs)
        print(f"Trained pure-Rust {args.method.upper()} estimator in {time.perf_counter() - t0:.2f} s")

        prior_flux = prob.sample_prior(n=args.n_cohort)
        x_cohort = prob.simulate(prior_flux, n_obs=1)

        t1 = time.perf_counter()
        results = est.infer_batch(x_cohort, n_samples=500)
        ms = (time.perf_counter() - t1) * 1000.0
        print(f"Inferred {len(results)} cohort samples in {ms:.1f} ms")
        print(next(iter(results.values())).summary().head(8).round(4))
        return 0
    except fluxxy.LicenseError as exc:
        print(f"\n[License Gate] Training blocked cleanly: {exc}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
