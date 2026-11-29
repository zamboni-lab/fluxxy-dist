"""02_custom_network_and_fluxml.py — Custom reaction networks and FluxML (.fml) loading in FLUXXY."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import fluxxy


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Custom network & FluxML demo.")
    parser.add_argument("--inspect-only", action="store_true", help="Stop after structural inspection and FVA")
    args = parser.parse_args(argv)

    print("=== 1. Load Custom Branching Network ===")
    custom = fluxxy.FluxProblem.from_reactions(
        reactions=[
            {"id": "v_in", "lower_bound": 10.0, "upper_bound": 10.0, "atom_map_str": "∅ --> A/abc"},
            {"id": "v_gly", "lower_bound": 0.0, "upper_bound": 10.0, "atom_map_str": "A/abc --> B/abc"},
            {"id": "v_ppp", "lower_bound": 0.0, "upper_bound": 10.0, "atom_map_str": "A/abc --> C/bc + CO2/a"},
            {"id": "v_b_out", "lower_bound": 0.0, "upper_bound": 10.0, "atom_map_str": "B/abc --> ∅"},
            {"id": "v_c_out", "lower_bound": 0.0, "upper_bound": 10.0, "atom_map_str": "C/ab --> ∅"},
            {"id": "v_co2", "lower_bound": 0.0, "upper_bound": 10.0, "atom_map_str": "CO2/a --> ∅"},
        ],
        tracers=[{"id": "T1", "inputs": {"A": [("100", 0.5, 1.0), ("111", 0.5, 1.0)]}}],
        measurements=[
            {"id": "B_mdv", "met_id": "B", "formula": "C3H6O3", "n_c13": [0, 1, 2, 3]},
            {"id": "C_mdv", "met_id": "C", "formula": "C2H4O2", "n_c13": [0, 1, 2]},
        ],
        name="custom_branch",
    )
    print(custom)
    print(custom.fva())

    here = os.path.dirname(os.path.abspath(__file__))
    ecoli_fml = os.path.join(here, "ecoli_model_level_3.fml")
    if os.path.isfile(ecoli_fml):
        print("\n=== 2. Load 13CFLUX2 FluxML File (ecoli_model_level_3.fml) ===")
        ec = fluxxy.FluxProblem.from_fluxml(ecoli_fml)
        print(f"Loaded {ec.name}: free_dim={ec.free_dim} (net={ec.net_dim}, xch={ec.xch_dim})")
        center = ec.theta_to_fluxes(np.zeros((1, ec.free_dim)))
        print("Center net fluxes (first 6):", center.iloc[0, :6].to_dict())

    if args.inspect_only:
        print("\n[--inspect-only enabled: exiting before licensed simulation]")
        return 0

    try:
        x_sim = custom.simulate(n_obs=1)
        res = custom.infer(x_sim.iloc[0], method="smc", n_samples=150)
        print("\nPosterior summary:")
        print(res.summary().round(4))
        return 0
    except fluxxy.LicenseError as exc:
        print(f"\n[License Gate] Simulation blocked cleanly: {exc}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
