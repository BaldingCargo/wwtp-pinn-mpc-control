"""
Sensitivity Analysis for Wastewater Chemical Phosphorus Removal Control Strategies.

Evaluates Fixed Dosing, Feedback PI, and MPC across:
    1. Hydraulic Retention Time (HRT): 1.0, 1.5, 2.0, 3.0, 4.0 h
    2. Influent Shock Intensity Multiplier: 0.5, 0.75, 1.0, 1.25, 1.5
    3. Effluent Sensor Measurement Noise std: 0.00, 0.015, 0.04, 0.08, 0.12 mg/L
    4. Plant-Model Kinetic Mismatch (MPC internal k_max error): -30%, -15%, 0%, +15%, +30%

Outputs reproducible CSV tables to simulation/results/.
"""

from pathlib import Path
import pandas as pd

from model import ReactorParams
from run_experiment import simulate_scenario


def run_sensitivity():
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. HRT sweep (varying effective volume V at nominal Q0 = 1000 m^3/h)
    hrt_rows = []
    for hrt in [1.0, 1.5, 2.0, 3.0, 4.0]:
        p = ReactorParams(V=1000.0 * hrt)
        _, s = simulate_scenario(true_params=p, seed=42)
        for strat, m in s["strategies"].items():
            hrt_rows.append({"HRT_h": hrt, "Strategy": strat, **m})
    df_hrt = pd.DataFrame(hrt_rows)
    df_hrt.to_csv(out_dir / "sensitivity_hrt.csv", index=False)

    # 2. Shock intensity sweep
    shock_rows = []
    for scale in [0.5, 0.75, 1.0, 1.25, 1.5]:
        p = ReactorParams()
        _, s = simulate_scenario(true_params=p, shock_scale=scale, seed=42)
        for strat, m in s["strategies"].items():
            shock_rows.append({"Shock_Scale": scale, "Strategy": strat, **m})
    df_shock = pd.DataFrame(shock_rows)
    df_shock.to_csv(out_dir / "sensitivity_shock.csv", index=False)

    # 3. Sensor measurement noise sweep
    noise_rows = []
    for sigma in [0.0, 0.015, 0.04, 0.08, 0.12]:
        p = ReactorParams()
        _, s = simulate_scenario(true_params=p, meas_noise_std=sigma, seed=42)
        for strat, m in s["strategies"].items():
            noise_rows.append({"Noise_mg_L": sigma, "Strategy": strat, **m})
    df_noise = pd.DataFrame(noise_rows)
    df_noise.to_csv(out_dir / "sensitivity_noise.csv", index=False)

    # 4. Plant-model mismatch sweep (tests MPC vulnerability when internal k_max drifts)
    mismatch_rows = []
    for rel_err in [-0.30, -0.15, 0.0, 0.15, 0.30]:
        p_true = ReactorParams()
        p_mod = ReactorParams(k_max=p_true.k_max * (1.0 + rel_err))
        _, s = simulate_scenario(true_params=p_true, model_params=p_mod, seed=42)
        for strat, m in s["strategies"].items():
            mismatch_rows.append({"Model_kmax_Err_pct": int(round(rel_err * 100)), "Strategy": strat, **m})
    df_mis = pd.DataFrame(mismatch_rows)
    df_mis.to_csv(out_dir / "sensitivity_mismatch.csv", index=False)

    print("=== HRT SENSITIVITY (Total Chem kg Al / Exceedance h / Max TP mg/L) ===")
    print(df_hrt[["HRT_h", "Strategy", "total_chem_kg_Al", "exceed_hours", "max_C_eff_mg_L", "mean_C_eff_mg_L"]].to_string(index=False))
    print("\n=== SHOCK INTENSITY SENSITIVITY ===")
    print(df_shock[["Shock_Scale", "Strategy", "total_chem_kg_Al", "exceed_hours", "max_C_eff_mg_L", "mean_C_eff_mg_L"]].to_string(index=False))
    print("\n=== SENSOR NOISE SENSITIVITY ===")
    print(df_noise[["Noise_mg_L", "Strategy", "total_chem_kg_Al", "exceed_hours", "max_C_eff_mg_L", "mean_ctrl_du"]].to_string(index=False))
    print("\n=== MODEL MISMATCH SENSITIVITY (MPC internal k_max error) ===")
    print(df_mis[df_mis["Strategy"].isin(["Feedback_PI", "MPC"])][["Model_kmax_Err_pct", "Strategy", "total_chem_kg_Al", "exceed_hours", "max_C_eff_mg_L"]].to_string(index=False))


if __name__ == "__main__":
    run_sensitivity()
