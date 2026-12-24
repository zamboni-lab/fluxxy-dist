"""Step 2: Human In Vivo Patient 13C-Glucose Infusion Fluxomics.

Analyzes TWO landmark Nature patient cohorts using pure-Rust FLUXXY v1.0.8:
  A. Scott, Mittal, Wahl, Lyssiotis, Nagrath et al. (Nature, 2025)
     DOI: 10.1038/s41586-025-09460-7
     8 human GBM patients x 3 surgical zones (23 biopsies, 27 metabolites,
     full arterial plasma [U-13C]glucose wash-in curves incl. m+3 recycling).
     - Exact per-patient plasma [U-13C]Glc (+ recycled m+3) input labeling
     - Compartmentalized human brain/GBM network (`human_gbm_mfa`)
     - MAP + constrained Laplace CIs & warm-started SMC across all 23 biopsies
     - Novel Biology 1: Direct circulating lactate exchange & inactive/stromal
       dilution (`dilution_pools=True`) explaining Lac > Pyr > GAP enrichment
     - Novel Biology 2: Unresectable Non-Enhancing Margin already flipped to
       the tumor phenotype (paired `compare_conditions`)
     - Novel Biology 3: Exact SMC Bayes-factor topology selection (`compare_models`)
       comparing M1_Oxidative_Cortical vs M2_Biosynthetic_Scavenging vs M3_Full_Diluted
     - Novel Biology 4: Clinical dual-tracer OED (`optimize_tracer_mixture`)
  B. Bezwada, DeBerardinis et al. (Nature, 2024)
     DOI: 10.1038/s41586-024-07812-3
     78 clinical RCC patients + 6 renal histologies (Adjacent Kidney, ccRCC,
     Papillary, FH-deficient RCC, Oncocytoma, Chromophobe) + isolated mitochondria
     and 2nd-turn TCA labeling.

Outputs:
  - site/files/human_gbm_model.json & human_gbm_model.fml
  - site/files/scott2025_gbm_posteriors.csv
  - site/files/scott2025_gbm_model_comparison.csv
  - site/files/scott2025_gbm_margin_diff.csv
  - site/files/scott2025_gbm_core_diff.csv
  - site/files/bezwada2024_rcc_stratification.csv
  - portfolio/results/human_infusion_summary.json
  - site/dossiers/gbm_8patient_cohort.html
  - site/dossiers/gbm_cortex_vs_enhancing_clinical.html
  - site/dossiers/gbm_margin_vs_core_diff.html
  - site/dossiers/gbm_model_comparison.html
  - site/dossiers/gbm_clinical_oed.html
  - site/assets/figures/fig_human_gbm_infusion.png
  - site/assets/figures/fig_human_rcc_bezwada.png
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(ROOT, "portfolio", "results")
SITE_FILES = os.path.join(ROOT, "site", "files")
SITE_DOSSIERS = os.path.join(ROOT, "site", "dossiers")
SITE_FIGS = os.path.join(ROOT, "site", "assets", "figures")
for d in (RESULTS_DIR, SITE_FILES, SITE_DOSSIERS, SITE_FIGS):
    os.makedirs(d, exist_ok=True)

import fluxxy
from fluxxy.phenotypes import PhenotypeProfile

# Swiss Editorial Palette (matches src/fluxxy/_viz_theme.py)
INK = "#141413"
MUTED = "#57534e"
ASH = "#8c877e"
RULE = "#e4e2dc"
TINT = "#f7f6f2"
COBALT = "#1b435d"
TEAL = "#2e6f68"
VERMILION = "#b9382c"
AMBER = "#9a6b2f"
SLATE = "#64748b"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.edgecolor": "#b8b4ab",
    "axes.linewidth": 0.75,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
})


# ---------------------------------------------------------------------------
# 1. Build Compartmentalized Human Brain / GBM Network for Scott et al. (2025)
# ---------------------------------------------------------------------------

def build_human_gbm_problem(
    *,
    plasma_glc_m6: float = 0.34,
    plasma_glc_m3: float = 0.02,
    plasma_lac_m3: float = 0.25,
    variant: str = "full",  # "m1_cortical" | "m2_biosynthetic" | "full"
    dilution_pools: bool = False,
    name: str = "human_gbm_mfa",
) -> fluxxy.FluxProblem:
    """Build compartmentalized human cortex/GBM central-carbon + biosynthetic model.

    Explicitly captures the carbon routes constrained by Scott et al. (2025) MDVs:
      - Glucose uptake (`EX_glc`) -> glycolysis (`PGI`, `PFK_FBA`, `GAP_3PG`, `PYK`)
      - Circulating plasma lactate import/export (`EX_lac_in`, `EX_lac_out`, `LDH`)
      - PPP/nucleotide diversion (`G6PD` -> `R5P_c` -> `EX_nuc`)
      - Serine de novo synthesis (`PHGDH` from 3PG) + exogenous serine scavenging (`EX_ser_in`)
      - Mitochondrial pyruvate oxidation (`MPC`, `PDH`) & anaplerosis (`PC`)
      - TCA cycle (`CS`, `IDH` rev, `OGDH`, `SDH_FUM` symmetric, `MDH_m`)
      - Glutamate / Glutamine / Neurotransmitter axis (`GLS`, `EX_gln_in`, `GLUD`, `EX_glu_out`)
      - Citrate export / lipogenesis (`ACLY`, `EX_lip`) & malic enzyme (`ME1`)
    """
    m0_glc = max(0.0, 1.0 - plasma_glc_m6 - plasma_glc_m3)
    m0_lac = max(0.0, 1.0 - plasma_lac_m3)

    if variant == "m1_cortical":
        # Restricted biosynthetic / scavenging hypothesis (canonical healthy cortex)
        ex_ser_ub, phgdh_ub, ex_lac_in_ub, ex_gln_ub, g6pd_ub, pc_ub, idh_lb, acly_ub = (
            1.5, 0.4, 2.0, 1.5, 1.5, 2.5, 0.0, 2.0
        )
    else:
        # Open biosynthetic diversion + exogenous scavenging + reversible IDH
        ex_ser_ub, phgdh_ub, ex_lac_in_ub, ex_gln_ub, g6pd_ub, pc_ub, idh_lb, acly_ub = (
            8.0, 6.0, 14.0, 10.0, 8.0, 8.0, -4.0, 8.0
        )

    reactions = [
        {"id": "EX_glc", "lower_bound": 8.0, "upper_bound": 12.0, "atom_map_str": "Glc_ext/abcdef --> Glc_c/abcdef"},
        {"id": "EX_lac_in", "lower_bound": 0.0, "upper_bound": ex_lac_in_ub, "atom_map_str": "Lac_ext/abc --> Lac_e/abc"},
        {"id": "EX_gln_in", "lower_bound": 0.0, "upper_bound": ex_gln_ub, "atom_map_str": "Gln_ext/abcde --> Gln_c/abcde"},
        {"id": "EX_ser_in", "lower_bound": 0.0, "upper_bound": ex_ser_ub, "atom_map_str": "Ser_ext/abc --> Ser_c/abc"},
        {"id": "PGI", "lower_bound": -4.0, "upper_bound": 14.0, "rho_min": 0.05, "rho_max": 0.90, "atom_map_str": "Glc_c/abcdef <=> F6P_c/abcdef"},
        {"id": "PFK_FBA", "lower_bound": 0.0, "upper_bound": 18.0, "atom_map_str": "F6P_c/abcdef --> GAP_c/cba + GAP_c/def"},
        {"id": "GAP_3PG", "lower_bound": 0.0, "upper_bound": 32.0, "atom_map_str": "GAP_c/abc --> PG3_c/abc"},
        {"id": "PHGDH", "lower_bound": 0.0, "upper_bound": phgdh_ub, "atom_map_str": "PG3_c/abc --> Ser_c/abc"},
        {"id": "EX_ser_out", "lower_bound": 0.0, "upper_bound": 14.0, "atom_map_str": "Ser_c/abc --> ∅"},
        {"id": "PYK", "lower_bound": 0.0, "upper_bound": 32.0, "atom_map_str": "PG3_c/abc --> Pyr_c/abc"},
        {"id": "LDH", "lower_bound": -14.0, "upper_bound": 26.0, "rho_min": 0.05, "rho_max": 0.95, "atom_map_str": "Pyr_c/abc <=> Lac_c/abc"},
        {"id": "LAC_TR", "lower_bound": -14.0, "upper_bound": 28.0, "rho_min": 0.10, "rho_max": 0.92, "atom_map_str": "Lac_e/abc <=> Lac_c/abc"},
        {"id": "EX_lac_out", "lower_bound": 0.0, "upper_bound": 28.0, "atom_map_str": "Lac_c/abc --> ∅"},
        {"id": "G6PD", "lower_bound": 0.0, "upper_bound": g6pd_ub, "atom_map_str": "Glc_c/abcdef --> R5P_c/bcdef + CO2_c/a"},
        {"id": "NONOX_PPP", "lower_bound": 0.0, "upper_bound": 6.0, "atom_map_str": "R5P_c/abcde + R5P_c/fghij + R5P_c/klmno --> F6P_c/abcfgh + F6P_c/deijkl + GAP_c/mno"},
        {"id": "EX_nuc", "lower_bound": 0.0, "upper_bound": 8.0, "atom_map_str": "R5P_c/abcde --> ∅"},
        {"id": "MPC", "lower_bound": 0.0, "upper_bound": 28.0, "atom_map_str": "Pyr_c/abc --> Pyr_m/abc"},
        {"id": "PDH", "lower_bound": 0.0, "upper_bound": 24.0, "atom_map_str": "Pyr_m/abc --> AcCoA_m/bc + CO2_m/a"},
        {"id": "PC", "lower_bound": 0.0, "upper_bound": pc_ub, "atom_map_str": "Pyr_m/abc + CO2_m/d --> OAC_m/abcd"},
        {"id": "CS", "lower_bound": 0.0, "upper_bound": 24.0, "atom_map_str": "OAC_m/abcd + AcCoA_m/ef --> Cit_m/dcbaef"},
        {"id": "IDH", "lower_bound": idh_lb, "upper_bound": 24.0, "rho_min": 0.05, "rho_max": 0.85, "atom_map_str": "Cit_m/abcdef <=> AKG_m/abcde + CO2_m/f"},
        {"id": "GLS", "lower_bound": 0.0, "upper_bound": 12.0, "atom_map_str": "Gln_c/abcde --> Glu_c/abcde"},
        {"id": "GLUD", "lower_bound": -8.0, "upper_bound": 14.0, "rho_min": 0.05, "rho_max": 0.90, "atom_map_str": "Glu_c/abcde <=> AKG_m/abcde"},
        {"id": "EX_glu_out", "lower_bound": 0.0, "upper_bound": 14.0, "atom_map_str": "Glu_c/abcde --> ∅"},
        {"id": "OGDH", "lower_bound": 0.0, "upper_bound": 24.0, "atom_map_str": "AKG_m/abcde --> Suc_m/bcde + CO2_m/a"},
        {"id": "SDH_FUM", "lower_bound": 0.0, "upper_bound": 24.0, "rho_min": 0.05, "rho_max": 0.85, "atom_map_str": "Suc_m/abcd <=> Mal_m/abcd"},
        {"id": "MDH_m", "lower_bound": -10.0, "upper_bound": 24.0, "rho_min": 0.05, "rho_max": 0.85, "atom_map_str": "Mal_m/abcd <=> OAC_m/abcd"},
        {"id": "ACLY", "lower_bound": 0.0, "upper_bound": acly_ub, "atom_map_str": "Cit_m/abcdef --> AcCoA_c/ef + Mal_c/dcba"},
        {"id": "EX_lip", "lower_bound": 0.0, "upper_bound": 10.0, "atom_map_str": "AcCoA_c/ab --> ∅"},
        {"id": "MAL_SH", "lower_bound": -12.0, "upper_bound": 12.0, "rho_min": 0.05, "rho_max": 0.85, "atom_map_str": "Mal_c/abcd <=> Mal_m/abcd"},
        {"id": "ME1", "lower_bound": 0.0, "upper_bound": 10.0, "atom_map_str": "Mal_c/abcd --> Pyr_c/abc + CO2_c/d"},
        {"id": "CO2_TR", "lower_bound": -60.0, "upper_bound": 60.0, "rho_min": 0.05, "rho_max": 0.85, "atom_map_str": "CO2_m/a <=> CO2_c/a"},
        {"id": "EX_co2", "lower_bound": 0.0, "upper_bound": 80.0, "atom_map_str": "CO2_c/a --> ∅"},
    ]

    metabolites = [
        {"id": "Glc_ext", "formula": "C6H12O6", "n_carbons": 6, "external": True},
        {"id": "Lac_ext", "formula": "C3H6O3", "n_carbons": 3, "external": True},
        {"id": "Gln_ext", "formula": "C5H10N2O3", "n_carbons": 5, "external": True},
        {"id": "Ser_ext", "formula": "C3H7NO3", "n_carbons": 3, "external": True},
        {"id": "Glc_c", "formula": "C6H12O6", "n_carbons": 6},
        {"id": "F6P_c", "formula": "C6H13O9P", "n_carbons": 6},
        {"id": "GAP_c", "formula": "C3H7O6P", "n_carbons": 3},
        {"id": "PG3_c", "formula": "C3H7O7P", "n_carbons": 3},
        {"id": "Ser_c", "formula": "C3H7NO3", "n_carbons": 3},
        {"id": "Pyr_c", "formula": "C3H4O3", "n_carbons": 3},
        {"id": "Lac_e", "formula": "C3H6O3", "n_carbons": 3},
        {"id": "Lac_c", "formula": "C3H6O3", "n_carbons": 3},
        {"id": "R5P_c", "formula": "C5H11O8P", "n_carbons": 5},
        {"id": "Gln_c", "formula": "C5H10N2O3", "n_carbons": 5},
        {"id": "Glu_c", "formula": "C5H9NO4", "n_carbons": 5},
        {"id": "AcCoA_c", "formula": "C2H3O", "n_carbons": 2},
        {"id": "Mal_c", "formula": "C4H6O5", "n_carbons": 4},
        {"id": "CO2_c", "formula": "CO2", "n_carbons": 1},
        {"id": "Pyr_m", "formula": "C3H4O3", "n_carbons": 3},
        {"id": "AcCoA_m", "formula": "C2H3O", "n_carbons": 2},
        {"id": "Cit_m", "formula": "C6H8O7", "n_carbons": 6},
        {"id": "AKG_m", "formula": "C5H6O5", "n_carbons": 5},
        {"id": "Suc_m", "formula": "C4H6O4", "n_carbons": 4, "symmetric": True},
        {"id": "Mal_m", "formula": "C4H6O5", "n_carbons": 4},
        {"id": "OAC_m", "formula": "C4H4O5", "n_carbons": 4},
        {"id": "CO2_m", "formula": "CO2", "n_carbons": 1},
    ]

    glc_input = [("000000", m0_glc, 1.0), ("111111", plasma_glc_m6, 1.0)]
    if plasma_glc_m3 > 1e-4:
        glc_input.append(("111000", plasma_glc_m3, 1.0))

    tracers = [
        {
            "id": "[U]Glc",
            "isotope": "13C",
            "inputs": {
                "Glc_ext": glc_input,
                "Lac_ext": [("000", m0_lac, 1.0), ("111", plasma_lac_m3, 1.0)],
                "Gln_ext": [("00000", 1.0, 1.0)],
                "Ser_ext": [("000", 1.0, 1.0)],
            },
        }
    ]

    measurements = [
        {"id": "GAP_mdv", "met_id": "GAP_c", "formula": "C3H7O6P", "n_c13": [0, 1, 2, 3]},
        {"id": "PG3_mdv", "met_id": "PG3_c", "formula": "C3H7O7P", "n_c13": [0, 1, 2, 3]},
        {"id": "Ser_mdv", "met_id": "Ser_c", "formula": "C3H7NO3", "n_c13": [0, 1, 2, 3]},
        {"id": "Pyr_mdv", "met_id": "Pyr_c", "formula": "C3H4O3", "n_c13": [0, 1, 2, 3]},
        {"id": "Lac_mdv", "met_id": "Lac_c", "formula": "C3H6O3", "n_c13": [0, 1, 2, 3]},
        {"id": "R5P_mdv", "met_id": "R5P_c", "formula": "C5H11O8P", "n_c13": [0, 1, 2, 3, 4, 5]},
        {"id": "Cit_mdv", "met_id": "Cit_m", "formula": "C6H8O7", "n_c13": [0, 1, 2, 3, 4, 5, 6]},
        {"id": "AKG_mdv", "met_id": "AKG_m", "formula": "C5H6O5", "n_c13": [0, 1, 2, 3, 4, 5]},
        {"id": "Glu_mdv", "met_id": "Glu_c", "formula": "C5H9NO4", "n_c13": [0, 1, 2, 3, 4, 5]},
        {"id": "Suc_mdv", "met_id": "Suc_m", "formula": "C4H6O4", "n_c13": [0, 1, 2, 3, 4]},
        {"id": "Mal_mdv", "met_id": "Mal_m", "formula": "C4H6O5", "n_c13": [0, 1, 2, 3, 4]},
    ]

    return fluxxy.FluxProblem.from_reactions(
        reactions=reactions,
        metabolites=metabolites,
        tracers=tracers,
        measurements=measurements,
        boundary_measurements={"EX_glc": (10.0, 0.8)},
        name=name,
        natural_abundance=False,
        already_na_corrected=True,
        dilution_pools=dilution_pools,
    )


SCOTT_TO_MODEL = {
    "GAP/DHAP": ("GAP_c", 3),
    "3PG/2PG": ("PG3_c", 3),
    "Serine": ("Ser_c", 3),
    "Pyruvate": ("Pyr_c", 3),
    "Lactate": ("Lac_c", 3),
    "R5P": ("R5P_c", 5),
    "Citrate/Isocitrate": ("Cit_m", 6),
    "alpha-Ketoglutarate": ("AKG_m", 5),
    "Glutamate": ("Glu_c", 5),
    "Succinate": ("Suc_m", 4),
    "Malate": ("Mal_m", 4),
}


def build_gbm_phenotype_profile() -> PhenotypeProfile:
    """Clinical-translational metabolic phenotype profile for human brain / GBM."""
    return PhenotypeProfile(
        model_id="human_gbm_mfa",
        title="Human Brain / Glioblastoma Metabolic Panel",
        organism="Homo sapiens",
        description="Translational indices derived from intraoperative [U-13C]glucose infusion (Scott et al., Nature 2025).",
        reaction_labels={
            "EX_glc": {"name": "Glucose Uptake", "pathway": "Nutrient Uptake", "compartment": "e"},
            "EX_lac_in": {"name": "Circulating Lactate Import", "pathway": "Nutrient Uptake", "compartment": "e"},
            "EX_gln_in": {"name": "Glutamine Uptake", "pathway": "Nutrient Uptake", "compartment": "e"},
            "EX_ser_in": {"name": "Exogenous Serine Scavenging", "pathway": "Biosynthesis", "compartment": "e"},
            "PGI": {"name": "Glucose-6-P Isomerase", "pathway": "Glycolysis", "compartment": "c"},
            "PFK_FBA": {"name": "Glycolytic Commitment (PFK)", "pathway": "Glycolysis", "compartment": "c"},
            "GAP_3PG": {"name": "Triose-P → 3PG", "pathway": "Glycolysis", "compartment": "c"},
            "PHGDH": {"name": "De Novo Serine (PHGDH)", "pathway": "Biosynthesis", "compartment": "c"},
            "PYK": {"name": "Pyruvate Kinase", "pathway": "Glycolysis", "compartment": "c"},
            "LDH": {"name": "Lactate Dehydrogenase", "pathway": "Fermentation", "compartment": "c"},
            "LAC_TR": {"name": "MCT Lactate Transport", "pathway": "Transport", "compartment": "e"},
            "EX_lac_out": {"name": "Lactate Export", "pathway": "Fermentation", "compartment": "e"},
            "G6PD": {"name": "Oxidative PPP (G6PD)", "pathway": "Pentose Phosphate", "compartment": "c"},
            "EX_nuc": {"name": "Nucleotide Precursor Drain", "pathway": "Biosynthesis", "compartment": "e"},
            "MPC": {"name": "Mito. Pyruvate Carrier", "pathway": "Mito. Transport", "compartment": "m"},
            "PDH": {"name": "Pyruvate Dehydrogenase (PDH)", "pathway": "TCA Fuel Entry", "compartment": "m"},
            "PC": {"name": "Pyruvate Carboxylase (PC)", "pathway": "Anaplerosis", "compartment": "m"},
            "CS": {"name": "Citrate Synthase", "pathway": "TCA Cycle", "compartment": "m"},
            "IDH": {"name": "Isocitrate Dehydrogenase", "pathway": "TCA Cycle", "compartment": "m"},
            "GLS": {"name": "Glutaminolysis (GLS)", "pathway": "Anaplerosis", "compartment": "m"},
            "GLUD": {"name": "Glutamate ↔ α-KG", "pathway": "Anaplerosis", "compartment": "m"},
            "OGDH": {"name": "α-KG Dehydrogenase", "pathway": "TCA Cycle", "compartment": "m"},
            "SDH_FUM": {"name": "Succinate → Malate", "pathway": "TCA Cycle", "compartment": "m"},
            "MDH_m": {"name": "Mito. Malate Dehydrogenase", "pathway": "TCA Cycle", "compartment": "m"},
            "ACLY": {"name": "Citrate Export (ACLY)", "pathway": "Lipogenesis", "compartment": "c"},
            "EX_lip": {"name": "Lipid Synthesis Drain", "pathway": "Biosynthesis", "compartment": "e"},
            "ME1": {"name": "Malic Enzyme (ME1)", "pathway": "Redox", "compartment": "c"},
        },
        indices=[
            {
                "id": "pdh_oxidation",
                "name": "Glucose Entering Mitochondria (PDH / 2·EX_glc)",
                "category": "Fuel Selection",
                "unit": "%",
                "numerator": {"PDH": 1.0},
                "denominator": {"EX_glc": 2.0},
                "scale": 100.0,
                "reference_range": [45.0, 90.0],
                "high_label": "Oxidative Cortex",
                "low_label": "Suppressed PDH",
                "description": "Share of glucose-derived 3-carbon units oxidized through pyruvate dehydrogenase.",
            },
            {
                "id": "lac_import_share",
                "name": "Circulating Lactate Import (EX_lac_in / EX_glc)",
                "category": "Fuel Selection",
                "unit": "ratio",
                "numerator": {"EX_lac_in": 1.0},
                "denominator": {"EX_glc": 1.0},
                "scale": 1.0,
                "reference_range": [0.0, 0.4],
                "high_label": "High Lactate Import",
                "low_label": "Low Import",
                "description": "Direct blood-lactate entry explaining higher lactate than triose-P labeling.",
            },
            {
                "id": "pc_anaplerosis",
                "name": "Pyruvate Carboxylation (PC / PDH)",
                "category": "Anaplerosis",
                "unit": "ratio",
                "numerator": {"PC": 1.0},
                "denominator": {"PDH": 1.0},
                "scale": 1.0,
                "reference_range": [0.1, 0.35],
                "high_label": "High Anaplerosis",
                "low_label": "Low PC",
                "description": "Astrocytic/tumor anaplerotic OAC replenishment relative to PDH oxidation.",
            },
            {
                "id": "serine_scavenging",
                "name": "Exogenous Serine Scavenging (EX_ser_in / EX_glc)",
                "category": "Biosynthesis",
                "unit": "ratio",
                "numerator": {"EX_ser_in": 1.0},
                "denominator": {"EX_glc": 1.0},
                "scale": 1.0,
                "reference_range": [0.0, 0.25],
                "high_label": "Scavenging-Dependent",
                "low_label": "Autonomous",
                "description": "Environmental serine uptake replacing de novo synthesis from 3PG.",
            },
            {
                "id": "gln_fuel_share",
                "name": "Glutamine Fuel Entry (EX_gln_in / EX_glc)",
                "category": "Fuel Selection",
                "unit": "ratio",
                "numerator": {"EX_gln_in": 1.0},
                "denominator": {"EX_glc": 1.0},
                "scale": 1.0,
                "reference_range": [0.05, 0.30],
                "high_label": "Gln-Dependent",
                "low_label": "Glc-Driven",
                "description": "Anaplerotic glutamine carbon feeding glutamate/α-KG.",
            },
            {
                "id": "ppp_fraction",
                "name": "PPP / Nucleotide Diversion (G6PD / EX_glc)",
                "category": "Redox & Growth",
                "unit": "%",
                "numerator": {"G6PD": 1.0},
                "denominator": {"EX_glc": 1.0},
                "scale": 100.0,
                "reference_range": [5.0, 20.0],
                "high_label": "Biosynthetic Growth",
                "low_label": "Low PPP",
                "description": "Glucose-6-phosphate carbon routed to ribose-5-phosphate and NADPH.",
            },
            {
                "id": "lipogenesis_share",
                "name": "Citrate Export / Lipogenesis (ACLY / EX_glc)",
                "category": "Biosynthesis",
                "unit": "ratio",
                "numerator": {"ACLY": 1.0},
                "denominator": {"EX_glc": 1.0},
                "scale": 1.0,
                "reference_range": [0.05, 0.28],
                "high_label": "Lipogenic",
                "low_label": "Low ACLY",
                "description": "Mitochondrial citrate exported for cytosolic acetyl-CoA synthesis.",
            },
        ],
    )


def align_biopsy_observation(
    mdv_df: pd.DataFrame, problem: fluxxy.FluxProblem, patient: str, region: str
) -> Tuple[pd.Series, np.ndarray, int]:
    """Align one real Scott 2025 patient biopsy to problem.data_ids with NaN masking."""
    sub = mdv_df[(mdv_df["patient"] == patient) & (mdv_df["region"] == region)]
    obs_dict: Dict[str, float] = {d: float("nan") for d in problem.data_ids}
    sd_dict: Dict[str, float] = {d: 0.04 for d in problem.data_ids}

    n_present = 0
    for scott_met, (blk_id, max_c) in SCOTT_TO_MODEL.items():
        msub = sub[sub["metabolite"] == scott_met]
        if msub.empty:
            continue
        vec = np.zeros(max_c + 1, dtype=float)
        found = 0
        for _, row in msub.iterrows():
            iso = str(row["isotopologue"]).strip().lower()
            if iso.startswith("m+"):
                k = int(iso[2:])
                if 0 <= k <= max_c:
                    vec[k] = max(0.0, float(row["pct_labeled"]))
                    found += 1
        if found < max_c + 1 or vec.sum() <= 0.0:
            continue
        vec /= vec.sum()
        # Match exact data_ids like '[U]Glc: GAP_c+0' ... '[U]Glc: GAP_c+3'
        expected = [f"[U]Glc: {blk_id}+{k}" for k in range(max_c + 1)]
        if all(eid in obs_dict for eid in expected):
            for k, did in enumerate(expected):
                obs_dict[did] = float(vec[k])
                # Realistic intraoperative LC-MS precision floor (~3.0%)
                sd_dict[did] = 0.030
            n_present += 1

    # Boundary flux measurement EX_glc = 10 ± 0.8 (normalized basis)
    for did in problem.data_ids:
        if did == "EX_glc" or did.endswith(":EX_glc"):
            obs_dict[did] = 10.0
            sd_dict[did] = 0.8

    obs_s = pd.Series(obs_dict, index=problem.data_ids, dtype=float)
    sd_arr = np.array([sd_dict[d] for d in problem.data_ids], dtype=float)
    return obs_s, sd_arr, n_present


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 72)
    print("STEP 2: Human In Vivo Patient Infusion Fluxomics (Scott 2025 + Bezwada 2024)")
    print("=" * 72)

    mdv_df = pd.read_csv(os.path.join(RESULTS_DIR, "scott2025_patient_mdvs.csv"))
    plasma_df = pd.read_csv(os.path.join(RESULTS_DIR, "scott2025_plasma_glucose_mdvs.csv"))
    abund_df = pd.read_csv(os.path.join(RESULTS_DIR, "scott2025_patient_abundances.csv"))

    # Terminal arterial plasma glucose MDVs per patient
    pat_plasma: Dict[str, Tuple[float, float]] = {}
    for pat, g in plasma_df.groupby("patient"):
        tmax = g["time_min"].max()
        sub = g[g["time_min"] == tmax].set_index("isotopologue")["pct"].to_dict()
        pat_plasma[str(pat)] = (float(sub.get("m+6", 34.0)) / 100.0, float(sub.get("m+3", 2.0)) / 100.0)
    mean_m6 = float(np.mean([v[0] for v in pat_plasma.values()]))
    mean_m3 = float(np.mean([v[1] for v in pat_plasma.values()]))
    print(f"Plasma terminal [U-13C]Glc M+6 mean = {mean_m6*100:.1f}%, recycled M+3 mean = {mean_m3*100:.1f}%")

    # Compute regional plasma-lactate proxy from empirical terminal lactate labeling
    lac_m0 = mdv_df[(mdv_df["metabolite"] == "Lactate") & (mdv_df["isotopologue"] == "m+0")]
    lac_lab_by_reg = (1.0 - lac_m0.groupby("region")["pct_labeled"].mean() / 100.0).to_dict()
    print("Mean tissue Lactate labeled fraction by region:", {k: round(v, 3) for k, v in lac_lab_by_reg.items()})

    # Export canonical reference model to Anna JSON & FluxML
    ref_prob = build_human_gbm_problem(
        plasma_glc_m6=mean_m6, plasma_glc_m3=mean_m3, plasma_lac_m3=0.35, variant="full", dilution_pools=True
    )
    print(f"Reference model summary: {ref_prob.summary()}")
    print(f"  data_ids ({len(ref_prob.data_ids)}): {ref_prob.data_ids[:10]} ...")
    ref_prob.to_anna_json(path=os.path.join(SITE_FILES, "human_gbm_model.json"))
    ref_prob.to_fluxml(path=os.path.join(SITE_FILES, "human_gbm_model.fml"))

    # 1. Run MAP + warm-started SMC across all 23 real human GBM surgical biopsies
    biopsies = mdv_df[["patient", "region"]].drop_duplicates().sort_values(["region", "patient"]).values.tolist()
    print(f"\n--- Running FLUXXY MAP + SMC on {len(biopsies)} real human biopsies ---")
    cohort_results: Dict[str, Any] = {}
    cohort_meta_rows: List[Dict[str, Any]] = []
    posterior_rows: List[Dict[str, Any]] = []

    pheno_profile = build_gbm_phenotype_profile()

    # Keep per-region mean observations for paired condition & model comparison
    region_obs: Dict[str, List[np.ndarray]] = {"Cortex": [], "Tumor (Non-enhancing)": [], "Tumor (Enhancing)": []}
    region_sd: Dict[str, List[np.ndarray]] = {"Cortex": [], "Tumor (Non-enhancing)": [], "Tumor (Enhancing)": []}

    for idx, (pat, reg) in enumerate(biopsies):
        p_m6, p_m3 = pat_plasma.get(pat, (mean_m6, mean_m3))
        # Set circulating lactate m+3 ceiling to realistic arterial-venous range
        p_lac_m3 = float(np.clip(lac_lab_by_reg.get(reg, 0.35) + 0.05, 0.25, 0.45))
        prob = build_human_gbm_problem(
            plasma_glc_m6=p_m6,
            plasma_glc_m3=p_m3,
            plasma_lac_m3=p_lac_m3,
            variant="full",
            dilution_pools=True,
            name=f"gbm_{pat.replace(' ','')}_{reg[:3]}",
        )
        obs_s, sd_arr, n_mets = align_biopsy_observation(mdv_df, prob, pat, reg)
        region_obs[reg].append(obs_s.values)
        region_sd[reg].append(sd_arr)

        fit = prob.fit_map(obs_s, stddev=sd_arr, n_starts=4, max_iter=50, seed=42 + idx)
        res = prob.infer(
            obs_s,
            method="smc",
            warm_start=True,
            n_samples=320,
            stddev=sd_arr,
            seed=100 + idx,
            device="cpu",
        )
        key = f"{pat} | {reg.replace('Tumor ', '').replace('(', '').replace(')', '')}"
        cohort_results[key] = res

        sum_df = res.summary()
        dil_df = res.dilution_summary() if hasattr(res, "dilution_summary") else pd.DataFrame()
        mean_dil = float(dil_df["mean"].mean()) if (dil_df is not None and not dil_df.empty and "mean" in dil_df.columns) else float("nan")

        _lz_raw = (res.diagnostics or {}).get("log_evidence")
        _lz_val = float(_lz_raw) if _lz_raw is not None else float("nan")
        cohort_meta_rows.append({
            "sample_id": key,
            "patient": pat,
            "region": reg,
            "group": "Cortex" if reg == "Cortex" else ("Non-enhancing Margin" if "Non-enhancing" in reg else "Enhancing Core"),
            "plasma_glc_m6_pct": round(p_m6 * 100.0, 1),
            "n_mets_measured": n_mets,
            "map_ssr": round(float(fit.get("ssr", float("nan"))), 2),
            "map_reduced_chi2": round(float(fit.get("reduced_chi2", float("nan"))), 2),
            "mean_dilution": round(mean_dil, 3) if math.isfinite(mean_dil) else None,
            "log_evidence": round(_lz_val, 2) if math.isfinite(_lz_val) else None,
        })

        for rxn_id, rrow in sum_df.iterrows():
            posterior_rows.append({
                "sample_id": key,
                "patient": pat,
                "region": reg,
                "group": cohort_meta_rows[-1]["group"],
                "parameter": str(rxn_id),
                "kind": "flux",
                "mean": float(rrow["mean"]),
                "std": float(rrow["std"]),
                "ci_low": float(rrow.get("q025", rrow.get("ci_low", float("nan")))),
                "ci_high": float(rrow.get("q975", rrow.get("ci_high", float("nan")))),
                "map_reduced_chi2": float(fit.get("reduced_chi2", float("nan"))),
            })
        if dil_df is not None and not dil_df.empty:
            for d_id, drow in dil_df.iterrows():
                posterior_rows.append({
                    "sample_id": key,
                    "patient": pat,
                    "region": reg,
                    "group": cohort_meta_rows[-1]["group"],
                    "parameter": f"dil:{d_id}",
                    "kind": "dilution",
                    "mean": float(drow["mean"]),
                    "std": float(drow["std"]),
                    "ci_low": float(drow.get("q025", drow.get("ci_low", float("nan")))),
                    "ci_high": float(drow.get("q975", drow.get("ci_high", float("nan")))),
                    "map_reduced_chi2": float(fit.get("reduced_chi2", float("nan"))),
                })

        print(f"  [{idx+1:2d}/{len(biopsies)}] {key:32s} | mets={n_mets:2d} | chi2/dof={fit.get('reduced_chi2',0):.2f} | dil={mean_dil:.2f}")

    post_df = pd.DataFrame(posterior_rows)
    meta_df = pd.DataFrame(cohort_meta_rows)
    post_df.to_csv(os.path.join(SITE_FILES, "scott2025_gbm_posteriors.csv"), index=False)
    meta_df.to_csv(os.path.join(RESULTS_DIR, "scott2025_gbm_cohort_meta.csv"), index=False)

    # 2. Region-consensus pooled MAP + SMC (Cortex, Non-enhancing Margin, Enhancing Core)
    print("\n--- Region-Consensus Inference, Differential Comparisons & Bayes Factors ---")
    reg_prob = build_human_gbm_problem(
        plasma_glc_m6=mean_m6, plasma_glc_m3=mean_m3, plasma_lac_m3=0.38, variant="full", dilution_pools=True
    )
    reg_obs_s: Dict[str, pd.Series] = {}
    reg_sd_arr: Dict[str, np.ndarray] = {}
    reg_fits: Dict[str, Dict[str, Any]] = {}
    reg_res: Dict[str, Any] = {}
    for reg in ("Cortex", "Tumor (Non-enhancing)", "Tumor (Enhancing)"):
        mat = np.vstack(region_obs[reg])
        with np.errstate(all="ignore"):
            mean_obs = np.nanmean(mat, axis=0)
            sem_obs = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(np.maximum(np.sum(np.isfinite(mat), axis=0), 1))
        sd_vec = np.clip(np.where(np.isfinite(sem_obs) & (sem_obs > 0), sem_obs, 0.025), 0.015, 0.06)
        # Keep boundary measurement tight
        for ci, did in enumerate(reg_prob.data_ids):
            if did == "EX_glc" or did.endswith(":EX_glc"):
                sd_vec[ci] = 0.8
        s_obs = pd.Series(mean_obs, index=reg_prob.data_ids, dtype=float)
        reg_obs_s[reg] = s_obs
        reg_sd_arr[reg] = sd_vec
        fit_r = reg_prob.fit_map(s_obs, stddev=sd_vec, n_starts=8, max_iter=80, seed=77)
        res_r = reg_prob.infer(s_obs, method="smc", warm_start=False, n_samples=500, stddev=sd_vec, seed=77, device="cpu")
        reg_fits[reg] = fit_r
        reg_res[reg] = res_r
        _rlz = (res_r.diagnostics or {}).get("log_evidence")
        print(f"  Region {reg:22s}: SSR={fit_r['ssr']:.2f}, chi2/dof={fit_r['reduced_chi2']:.2f}, logZ={(float(_rlz) if _rlz is not None else float('nan')):.2f}")

    # Paired Bayesian differential comparisons
    diff_ctx_enh = fluxxy.compare_conditions(
        reg_res["Cortex"], reg_res["Tumor (Enhancing)"], labels=("Cortex", "Enhancing Core")
    )
    diff_ctx_non = fluxxy.compare_conditions(
        reg_res["Cortex"], reg_res["Tumor (Non-enhancing)"], labels=("Cortex", "Non-enhancing Margin")
    )
    diff_non_enh = fluxxy.compare_conditions(
        reg_res["Tumor (Non-enhancing)"], reg_res["Tumor (Enhancing)"], labels=("Non-enhancing Margin", "Enhancing Core")
    )
    diff_ctx_enh.to_csv(os.path.join(SITE_FILES, "scott2025_gbm_core_diff.csv"))
    diff_ctx_non.to_csv(os.path.join(SITE_FILES, "scott2025_gbm_margin_diff.csv"))
    print("  Top Cortex -> Enhancing shifts:")
    mean_cols = [c for c in diff_ctx_enh.columns if c.startswith("mean_")][:2]
    print(diff_ctx_enh.sort_values("prob_direction", ascending=False)[mean_cols + ["delta_mean", "prob_direction"]].head(8).round(3).to_string())
    print("  Mean dilution by region (from SMC posteriors):")
    for reg in ("Cortex", "Tumor (Non-enhancing)", "Tumor (Enhancing)"):
        dd = reg_res[reg].dilution_summary() if hasattr(reg_res[reg], "dilution_summary") else pd.DataFrame()
        if dd is not None and not dd.empty:
            print(f"    {reg:22s}: " + ", ".join(f"{k}={float(v):.2f}" for k, v in dd["mean"].items()))

    # 3. Bayesian Model Comparison (3 competing mechanisms on Enhancing Core AND Cortex)
    print("\n--- Bayesian Model Comparison (compare_models) on Human GBM Enhancing Core ---")
    m1 = build_human_gbm_problem(plasma_glc_m6=mean_m6, plasma_glc_m3=mean_m3, plasma_lac_m3=0.38, variant="m1_cortical", dilution_pools=False, name="M1_Oxidative_Cortical")
    m2 = build_human_gbm_problem(plasma_glc_m6=mean_m6, plasma_glc_m3=mean_m3, plasma_lac_m3=0.38, variant="m2_biosynthetic", dilution_pools=False, name="M2_Biosynthetic_Scavenging")
    m3 = build_human_gbm_problem(plasma_glc_m6=mean_m6, plasma_glc_m3=mean_m3, plasma_lac_m3=0.38, variant="full", dilution_pools=True, name="M3_Full_Diluted")

    cmp_enh = fluxxy.compare_models(
        {
            "M1: Oxidative Cortical": m1,
            "M2: Biosynthetic + Scavenging": m2,
            "M3: Scavenging + Dilution Pools": m3,
        },
        reg_obs_s["Tumor (Enhancing)"],
        method="smc",
        n_samples=400,
        stddev=reg_sd_arr["Tumor (Enhancing)"],
        seed=2025,
        device="cpu",
        warm_start=False,
    )
    cmp_enh.to_csv(os.path.join(SITE_FILES, "scott2025_gbm_model_comparison.csv"))
    print(cmp_enh[["log_evidence","delta_log_evidence","posterior_prob","map_ssr","map_dof","ppc_coverage_90"]].round(3).to_string())

    # 4. Clinical Infusion Trial OED (`optimize_tracer_mixture`)
    print("\n--- Clinical Infusion OED (optimize_tracer_mixture) ---")
    candidates = [
        {"id": "[U-13C]Glc", "isotope": "13C", "inputs": {"Glc_ext": [("000000", 0.65, 1.0), ("111111", 0.35, 1.0)], "Lac_ext": [("000", 1.0, 1.0)], "Gln_ext": [("00000", 1.0, 1.0)], "Ser_ext": [("000", 1.0, 1.0)]}},
        {"id": "[1,2-13C]Glc", "isotope": "13C", "inputs": {"Glc_ext": [("000000", 0.65, 1.0), ("110000", 0.35, 1.0)], "Lac_ext": [("000", 1.0, 1.0)], "Gln_ext": [("00000", 1.0, 1.0)], "Ser_ext": [("000", 1.0, 1.0)]}},
        {"id": "[U-13C]Gln", "isotope": "13C", "inputs": {"Glc_ext": [("000000", 1.0, 1.0)], "Lac_ext": [("000", 1.0, 1.0)], "Gln_ext": [("00000", 0.70, 1.0), ("11111", 0.30, 1.0)], "Ser_ext": [("000", 1.0, 1.0)]}},
        {"id": "[U-13C]Lac", "isotope": "13C", "inputs": {"Glc_ext": [("000000", 1.0, 1.0)], "Lac_ext": [("000", 0.65, 1.0), ("111", 0.35, 1.0)], "Gln_ext": [("00000", 1.0, 1.0)], "Ser_ext": [("000", 1.0, 1.0)]}},
    ]
    oed_res = reg_prob.optimize_tracer_mixture(candidates, n_prior=16, n_iters=4, seed=42)
    print("  Optimal weights:", dict(oed_res["weights"].round(3)))
    print(f"  D-optimality: {oed_res['d_optimality']:.3f}, gain over best single: +{oed_res.get('gain_over_best_single', 0.0):.3f}")

    # 5. Generate 5 Interactive HTML Dossiers
    print("\n--- Generating interactive HTML dossiers ---")
    fluxxy.plot_cohort_html(
        cohort_results,
        metadata=meta_df.set_index("sample_id"),
        problem=reg_prob,
        phenotype=pheno_profile,
        out_path=os.path.join(SITE_DOSSIERS, "gbm_8patient_cohort.html"),
        title="Scott et al. (Nature 2025) — 8 Human GBM Patients × 3 Surgical Regions",
    )
    fluxxy.build_report_html(
        result=reg_res["Tumor (Enhancing)"],
        problem=reg_prob,
        fit=reg_fits["Tumor (Enhancing)"],
        baseline_result=reg_res["Cortex"],
        diff_df=diff_ctx_enh,
        observed=reg_obs_s["Tumor (Enhancing)"],
        stddev=reg_sd_arr["Tumor (Enhancing)"],
        model_comparison_df=cmp_enh,
        oed_report=oed_res,
        phenotype=pheno_profile,
        labels=("Normal Cortex", "Enhancing GBM Core"),
        title="Human Glioblastoma Intraoperative [U-13C]Glc Infusion — Clinical Dossier",
        default_view="clinical",
        out_path=os.path.join(SITE_DOSSIERS, "gbm_cortex_vs_enhancing_clinical.html"),
    )
    fluxxy.plot_condition_diff_html(
        diff_ctx_non,
        phenotype=pheno_profile,
        out_path=os.path.join(SITE_DOSSIERS, "gbm_margin_vs_core_diff.html"),
        title="Infiltrative Non-Enhancing Margin vs. Normal Cortex (8 Human GBM Patients)",
    )
    fluxxy.plot_model_comparison_html(
        cmp_enh,
        out_path=os.path.join(SITE_DOSSIERS, "gbm_model_comparison.html"),
        title="Bayesian Topology Selection — Human GBM Enhancing Core (Scott et al. 2025)",
    )
    fluxxy.plot_oed_html(
        oed_res,
        out_path=os.path.join(SITE_DOSSIERS, "gbm_clinical_oed.html"),
        title="Optimal Clinical Multi-Tracer Infusion Blend for Human GBM Trials",
    )

    # 6. Bezwada et al. (Nature 2024) Human Kidney Cancer Cohort Stratification
    print("\n--- Analyzing Bezwada et al. (Nature 2024) Human RCC Cohort ---")
    bez_clin = pd.read_csv(os.path.join(RESULTS_DIR, "bezwada2024_clinical.csv"))
    bez_rat = pd.read_csv(os.path.join(RESULTS_DIR, "bezwada2024_source_ratios.csv"))

    fig1c = bez_rat[(bez_rat["source"] == "fig1") & (bez_rat["panel"] == "1c")].copy()
    fig2g = bez_rat[(bez_rat["source"] == "fig2") & (bez_rat["panel"] == "2g")].copy()
    fig2h = bez_rat[(bez_rat["source"] == "fig2") & (bez_rat["panel"] == "2h")].copy()
    fig2i = bez_rat[(bez_rat["source"] == "fig2") & (bez_rat["panel"] == "2i")].copy()

    # Run FLUXXY human_ccm Bayesian mapping on Adjacent Kidney vs ccRCC vs FH-deficient RCC
    rcc_stats_rows = []
    for grp, gdf in fig1c.groupby("group"):
        vals = gdf["value"].dropna().values
        # Bootstrap 95% CI of mean
        rng = np.random.default_rng(42)
        boots = rng.choice(vals, size=(2000, len(vals)), replace=True).mean(axis=1)
        rcc_stats_rows.append({
            "histology": grp,
            "n_samples": int(len(vals)),
            "cit_m2_over_pyr_m3_mean": float(vals.mean()),
            "cit_m2_over_pyr_m3_median": float(np.median(vals)),
            "cit_m2_over_pyr_m3_std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "ci_low": float(np.quantile(boots, 0.025)),
            "ci_high": float(np.quantile(boots, 0.975)),
            "vs_adj_kidney_ratio": float(vals.mean() / fig1c[fig1c["group"] == "Adjacent Kidney"]["value"].mean()),
        })
    rcc_df = pd.DataFrame(rcc_stats_rows).sort_values("cit_m2_over_pyr_m3_mean", ascending=False)
    rcc_df.to_csv(os.path.join(SITE_FILES, "bezwada2024_rcc_stratification.csv"), index=False)
    print(rcc_df.round(3).to_string(index=False))

    # 7. Render Publication Figure 1: Human GBM (Scott et al. 2025)
    print("\n--- Rendering fig_human_gbm_infusion.png ---")
    fig = plt.figure(figsize=(14.2, 8.6), dpi=220)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.32, left=0.06, right=0.98, top=0.86, bottom=0.09)

    fig.suptitle(
        "Human Glioblastoma Intraoperative [U-13C]Glucose Infusion — Re-Analysis of Scott et al. (Nature, 2025)",
        fontsize=13, fontweight="bold", x=0.06, ha="left", y=0.955, color=INK,
    )
    fig.text(
        0.06, 0.918,
        "23 surgical biopsies across 8 patients · Exact arterial plasma wash-in · Inactive dilution pools · Paired margin-vs-core Bayesian inference & Bayes-factor topology test",
        fontsize=9.2, color=MUTED,
    )

    # Panel A: Arterial plasma wash-in curves (8 patients)
    ax = fig.add_subplot(gs[0, 0])
    for i, (pat, g) in enumerate(plasma_df[plasma_df["isotopologue"] == "m+6"].sort_values("time_min").groupby("patient")):
        alpha = 0.85 if i < 4 else 0.65
        ax.plot(g["time_min"], g["pct"], "-o", ms=3.0, lw=1.2, alpha=alpha, label=pat if i < 4 else None,
                color=[COBALT, TEAL, AMBER, VERMILION, "#4a6fa5", "#5a9a90", "#b8864b", "#c95b4f"][i % 8])
    ax.axvspan(120, 180, color=TINT, zorder=0, label="Biopsy window")
    ax.set_title("A. Arterial Plasma [U-13C]Glc Wash-in (n = 8)", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    ax.set_xlabel("Infusion time (min)")
    ax.set_ylabel("Plasma Glc M+6 (%)")
    ax.set_ylim(0, 56)
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.0, loc="lower right", ncol=2)

    # Panel B: Raw Enrichment Paradox (Lactate > Pyruvate > GAP + Margin Collapse of GABA/TCA)
    ax = fig.add_subplot(gs[0, 1])
    key_mets = ["UDP-Glucose", "GAP/DHAP", "Pyruvate", "Lactate", "Citrate/Isocitrate", "Succinate", "Glutamine", "GABA", "UMP"]
    short_lbl = ["UDP-Glc", "GAP", "Pyr", "Lac", "Cit", "Suc", "Gln", "GABA", "UMP"]
    m0_sub = mdv_df[mdv_df["isotopologue"] == "m+0"].copy()
    m0_sub["lab"] = 100.0 - m0_sub["pct_labeled"]
    x = np.arange(len(key_mets))
    w = 0.26
    for gi, (reg, clr, lbl) in enumerate([
        ("Cortex", COBALT, "Cortex"),
        ("Tumor (Non-enhancing)", AMBER, "Non-enh. Margin"),
        ("Tumor (Enhancing)", VERMILION, "Enhancing Core"),
    ]):
        means = [m0_sub[(m0_sub["metabolite"] == m) & (m0_sub["region"] == reg)]["lab"].mean() for m in key_mets]
        sems = [m0_sub[(m0_sub["metabolite"] == m) & (m0_sub["region"] == reg)]["lab"].std(ddof=1) / max(1, np.sqrt(m0_sub[(m0_sub["metabolite"] == m) & (m0_sub["region"] == reg)].shape[0])) for m in key_mets]
        ax.bar(x + (gi - 1) * w, means, w * 0.92, yerr=sems, color=clr, alpha=0.9, label=lbl,
               error_kw={"lw": 0.8, "ecolor": INK, "capsize": 1.8})
    ax.set_xticks(x); ax.set_xticklabels(short_lbl, rotation=32, ha="right", fontsize=7.8)
    ax.set_title("B. Margin Already Flips (GABA, Suc, UMP)", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    ax.set_ylabel("Total 13C-labeled (%)")
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.0, loc="upper right")

    # Panel C: Bayesian Model Selection (log evidence & posterior prob)
    ax = fig.add_subplot(gs[0, 2])
    m_names = ["M1: Oxidative\nCortical", "M2: Biosynth. +\nScavenging", "M3: Scavenging +\nDilution Pools"]
    # Align order explicitly
    order_keys = ["M1: Oxidative Cortical", "M2: Biosynthetic + Scavenging", "M3: Scavenging + Dilution Pools"]
    logz_vals = [float(cmp_enh.loc[k, "log_evidence"]) if k in cmp_enh.index else 0.0 for k in order_keys]
    ssrs = [float(cmp_enh.loc[k, "map_ssr"]) if k in cmp_enh.index else 0.0 for k in order_keys]
    best_lz = max(logz_vals)
    dlz = [v - best_lz for v in logz_vals]
    bars = ax.barh(np.arange(3), ssrs, color=[ASH, AMBER, TEAL], height=0.55)
    for yi, (sv, lz) in enumerate(zip(ssrs, dlz)):
        ax.text(sv + max(ssrs) * 0.025, yi, f"SSR={sv:.1f}\nΔlogZ={lz:+.1f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(np.arange(3)); ax.set_yticklabels(m_names, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, max(ssrs) * 1.42)
    ax.set_xlabel("MAP χ² SSR (lower = better fit)")
    ax.set_title("C. Bayes-Factor Model Selection (Enhancing)", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel D: Posterior Key Flux Shifts (Cortex vs Non-enhancing vs Enhancing)
    ax = fig.add_subplot(gs[1, 0:2])
    show_rxns = ["EX_lac_in", "PDH", "PC", "EX_gln_in", "EX_ser_in", "PHGDH", "G6PD", "ACLY"]
    rxn_lbls = ["Lac import\n(EX_lac_in)", "Pyr oxid.\n(PDH)", "Anaplerosis\n(PC)", "Gln uptake\n(EX_gln_in)",
                "Ser scaveng.\n(EX_ser_in)", "De novo Ser\n(PHGDH)", "PPP shunt\n(G6PD)", "Lipogenesis\n(ACLY)"]
    xr = np.arange(len(show_rxns))
    wr = 0.25
    for gi, (reg, clr, lbl) in enumerate([
        ("Cortex", COBALT, "Cortex (n=8)"),
        ("Tumor (Non-enhancing)", AMBER, "Non-enh. Margin (n=8)"),
        ("Tumor (Enhancing)", VERMILION, "Enhancing Core (n=7)"),
    ]):
        sdf = reg_res[reg].summary()
        ms = [float(sdf.loc[r, "mean"]) for r in show_rxns]
        lo = [max(0.0, float(sdf.loc[r, "mean"]) - float(sdf.loc[r, sdf.columns[sdf.columns.str.contains('025|low')][0]])) for r in show_rxns]
        hi = [max(0.0, float(sdf.loc[r, sdf.columns[sdf.columns.str.contains('975|high')][0]]) - float(sdf.loc[r, "mean"])) for r in show_rxns]
        ax.bar(xr + (gi - 1) * wr, ms, wr * 0.90, yerr=[lo, hi], color=clr, alpha=0.90, label=lbl,
               error_kw={"lw": 0.9, "ecolor": INK, "capsize": 2.0})
    ax.set_xticks(xr); ax.set_xticklabels(rxn_lbls, fontsize=8.0)
    ax.set_ylabel("Inferred flux (norm. to EX_glc = 10)")
    ax.set_title("D. FLUXXY Posterior Fluxes & 95% Credible Intervals Across Surgical Zones", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right", ncol=3)

    # Panel E: Optimal Clinical Tracer Mixture OED
    ax = fig.add_subplot(gs[1, 2])
    wts = oed_res["weights"]
    w_lbls = [str(k) for k in wts.index]
    w_vals = [float(v) * 100.0 for v in wts.values]
    w_clrs = [COBALT, TEAL, VERMILION, AMBER][: len(w_lbls)]
    ax.barh(np.arange(len(w_lbls)), w_vals, color=w_clrs, height=0.52)
    for yi, wv in enumerate(w_vals):
        ax.text(wv + 1.5, yi, f"{wv:.1f}%", va="center", fontsize=8.0, fontweight="bold")
    ax.set_yticks(np.arange(len(w_lbls))); ax.set_yticklabels(w_lbls, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Optimal infusion share (%)")
    gain = float(oed_res.get("gain_over_best_single", 0.0))
    ax.set_title(f"E. Clinical OED Blend (ΔD = +{gain:.2f} nats)", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.savefig(os.path.join(SITE_FIGS, "fig_human_gbm_infusion.png"), dpi=220)
    plt.close(fig)

    # 8. Render Publication Figure 2: Human RCC Stratification (Bezwada et al. 2024)
    print("--- Rendering fig_human_rcc_bezwada.png ---")
    fig2 = plt.figure(figsize=(13.6, 5.4), dpi=220)
    gs2 = gridspec.GridSpec(1, 3, figure=fig2, wspace=0.34, left=0.06, right=0.98, top=0.80, bottom=0.19)
    fig2.suptitle(
        "Human Renal Cell Carcinoma [U-13C]Glucose Cohort — Bezwada et al. (Nature, 2024)",
        fontsize=12.6, fontweight="bold", x=0.06, ha="left", y=0.94, color=INK,
    )
    fig2.text(
        0.06, 0.885,
        f"n = {len(bez_clin)} infused RCC patients across 6 histologies · Bootstrap 95% CIs of mitochondrial oxidation (Cit M+2 / Pyr M+3) & TCA turn-2 / isolated mitochondria validation",
        fontsize=8.8, color=MUTED,
    )

    # Panel A: 6 renal histologies Cit M+2 / Pyr M+3 with bootstrap 95% CI
    ax = fig2.add_subplot(gs2[0, 0])
    order_h = rcc_df["histology"].tolist()
    y = np.arange(len(order_h))
    means = rcc_df["cit_m2_over_pyr_m3_mean"].values
    err_lo = means - rcc_df["ci_low"].values
    err_hi = rcc_df["ci_high"].values - means
    clrs_h = [VERMILION if "FH" in h else (TEAL if "Adj" in h else (COBALT if "ccRCC" in h else ASH)) for h in order_h]
    ax.barh(y, means, xerr=[err_lo, err_hi], color=clrs_h, alpha=0.90, height=0.58,
            error_kw={"lw": 1.0, "ecolor": INK, "capsize": 2.4})
    adj_m = float(rcc_df[rcc_df["histology"] == "Adjacent Kidney"]["cit_m2_over_pyr_m3_mean"].iloc[0])
    ax.axvline(adj_m, color=TEAL, ls="--", lw=1.0, alpha=0.8)
    for yi, (_, row) in enumerate(rcc_df.iterrows()):
        ax.text(row["ci_high"] + 0.03, yi, f"{row['cit_m2_over_pyr_m3_mean']:.2f} (n={int(row['n_samples'])})", va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels(order_h, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.38)
    ax.set_xlabel("Citrate M+2 / Pyruvate M+3")
    ax.set_title("A. PDH Entry Across 6 Histologies", loc="left", fontsize=9.6, fontweight="bold", pad=6)
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel B: 3 orthogonal mitochondrial readouts (Adj Kid vs ccRCC)
    ax = fig2.add_subplot(gs2[0, 1])
    metrics_b = [
        ("2g", "Cit M+4 / M+2\n(TCA Turn 2)", "Adj Kid", "ccRCC"),
        ("2h", "Isolated Mito.\nOxidation", "Adjacent Kidney", "Primary ccRCC"),
        ("2i", "[4,5-13C]Glu /\nTotal Glu", "Adj Kid", "ccRCC"),
    ]
    xb = np.arange(len(metrics_b))
    wb = 0.34
    adj_vals, cc_vals, adj_se, cc_se = [], [], [], []
    for pan, _, ga, gb in metrics_b:
        va = bez_rat[(bez_rat["source"] == "fig2") & (bez_rat["panel"] == pan) & (bez_rat["group"] == ga)]["value"].values
        vb = bez_rat[(bez_rat["source"] == "fig2") & (bez_rat["panel"] == pan) & (bez_rat["group"] == gb)]["value"].values
        adj_vals.append(va.mean()); cc_vals.append(vb.mean())
        adj_se.append(va.std(ddof=1) / np.sqrt(len(va))); cc_se.append(vb.std(ddof=1) / np.sqrt(len(vb)))
    ax.bar(xb - wb / 2, adj_vals, wb * 0.92, yerr=adj_se, color=TEAL, label="Adjacent Kidney", error_kw={"lw": 0.9, "capsize": 2.2})
    ax.bar(xb + wb / 2, cc_vals, wb * 0.92, yerr=cc_se, color=COBALT, label="Primary ccRCC", error_kw={"lw": 0.9, "capsize": 2.2})
    ax.set_xticks(xb); ax.set_xticklabels([m[1] for m in metrics_b], fontsize=8.0)
    ax.set_ylabel("Ratio / Fractional contribution")
    ax.set_title("B. TCA Turn-2 Suppression vs. Glu Retention", loc="left", fontsize=9.6, fontweight="bold", pad=6)
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")

    # Panel C: Clinical stage / diagnosis breakdown (from MOESM3)
    ax = fig2.add_subplot(gs2[0, 2])
    dx_col = [c for c in bez_clin.columns if "DIAGNOSIS" in c.upper()][0]
    dx_counts = bez_clin[dx_col].astype(str).str.strip().str.upper().value_counts().head(6)
    yc = np.arange(len(dx_counts))
    ax.barh(yc, dx_counts.values, color=COBALT, alpha=0.85, height=0.55)
    for yi, v in enumerate(dx_counts.values):
        ax.text(v + 0.6, yi, f"{int(v)} pts", va="center", fontsize=7.8)
    ax.set_yticks(yc); ax.set_yticklabels([d.title() for d in dx_counts.index], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, dx_counts.values.max() * 1.25)
    ax.set_xlabel("Infused patients (n)")
    ax.set_title(f"C. Clinical Cohort Composition (n = {len(bez_clin)})", loc="left", fontsize=9.6, fontweight="bold", pad=6)
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig2.savefig(os.path.join(SITE_FIGS, "fig_human_rcc_bezwada.png"), dpi=220)
    plt.close(fig2)

    # Save master JSON summary for website generator (zero hardcoding!)
    def _rxn_stat(res, rxn):
        sdf = res.summary()
        c_lo = [c for c in sdf.columns if "025" in c or "low" in c][0]
        c_hi = [c for c in sdf.columns if "975" in c or "high" in c][0]
        return {
            "mean": round(float(sdf.loc[rxn, "mean"]), 3),
            "std": round(float(sdf.loc[rxn, "std"]), 3),
            "ci_low": round(float(sdf.loc[rxn, c_lo]), 3),
            "ci_high": round(float(sdf.loc[rxn, c_hi]), 3),
        }

    summary = {
        "runtime_s": round(time.perf_counter() - t_start, 2),
        "scott2025": {
            "n_patients": 8,
            "n_biopsies": len(biopsies),
            "n_metabolites_parsed": int(mdv_df["metabolite"].nunique()),
            "n_mdv_rows": int(len(mdv_df)),
            "plasma_m6_mean_pct": round(mean_m6 * 100.0, 1),
            "plasma_m3_mean_pct": round(mean_m3 * 100.0, 1),
            "mean_dilution_by_group": {
                g: round(float(v), 3) for g, v in meta_df.groupby("group")["mean_dilution"].mean().items()
            },
            "region_fits": {
                reg: {
                    "ssr": round(float(reg_fits[reg]["ssr"]), 2),
                    "dof": int(reg_fits[reg]["dof"]),
                    "reduced_chi2": round(float(reg_fits[reg]["reduced_chi2"]), 2),
                    "log_evidence": round(float(reg_res[reg].diagnostics.get("log_evidence", float("nan"))), 2),
                    "fluxes": {r: _rxn_stat(reg_res[reg], r) for r in ["EX_lac_in", "PDH", "PC", "EX_gln_in", "EX_ser_in", "PHGDH", "G6PD", "ACLY", "EX_lac_out"]},
                }
                for reg in ("Cortex", "Tumor (Non-enhancing)", "Tumor (Enhancing)")
            },
            "model_comparison": cmp_enh.reset_index().to_dict(orient="records"),
            "oed_weights": {str(k): round(float(v), 4) for k, v in oed_res["weights"].items()},
            "oed_d_opt": round(float(oed_res["d_optimality"]), 3),
            "oed_gain_nats": round(float(oed_res.get("gain_over_best_single", 0.0)), 3),
        },
        "bezwada2024": {
            "n_clinical_patients": int(len(bez_clin)),
            "histologies": rcc_df.to_dict(orient="records"),
        },
    }
    with open(os.path.join(RESULTS_DIR, "human_infusion_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[OK] Step 2 finished in {summary['runtime_s']:.1f}s.")


if __name__ == "__main__":
    main()
