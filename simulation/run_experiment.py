"""
Main Experiment Runner for Dynamic Influent Shock Simulation.

Runs the three control strategies under identical influent disturbances, initial
conditions, hydraulic/analyzer lag, and actuator constraints, saves full time-series
CSV and summary JSON metrics to simulation/results/.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from model import ReactorParams, generate_influent_profile, rk4_step, steady_state_dose_for_target
from controllers import FixedDosingController, FeedbackPIController, RecedingHorizonMPC, MPCConfig


def simulate_scenario(
    true_params: ReactorParams,
    model_params: ReactorParams | None = None,
    T_hours: float = 48.0,
    dt_sim: float = 1.0 / 12.0,      # 5-min plant integration step
    dt_ctrl: float = 0.25,           # 15-min control update step
    shock_scale: float = 1.0,
    meas_noise_std: float = 0.015,   # Online TP analyzer noise (mg P/L)
    fcst_noise_rel: float = 0.05,    # Realistic 5% relative influent forecast uncertainty
    u_fixed: float | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Run all three controllers on the exact same plant & disturbance realization."""
    if model_params is None:
        model_params = ReactorParams(**true_params.__dict__)

    n_steps = int(round(T_hours / dt_sim)) + 1
    ctrl_ratio = int(round(dt_ctrl / dt_sim))
    delay_steps = max(1, int(round(true_params.tau_d / dt_sim)))

    t_grid = np.linspace(0.0, T_hours, n_steps)
    Q, C_in = generate_influent_profile(t_grid, shock_scale=shock_scale, seed=seed)

    # Identical initial steady-state condition
    C0 = 0.36
    u0 = steady_state_dose_for_target(C_in[0], Q[0], C0, true_params)

    # Fixed dosing benchmark: conservative dosing calibrated to ~85th percentile load
    # (represents realistic operator practice to keep baseline + moderate peaks safe)
    if u_fixed is None:
        Q_85 = float(np.percentile(Q, 85))
        Cin_85 = float(np.percentile(C_in, 85))
        u_fixed = steady_state_dose_for_target(Cin_85, Q_85, 0.44, true_params)

    # Pre-generate identical sensor noise and forecast noise realizations
    rng = np.random.default_rng(seed + 1000)
    meas_noise = rng.normal(0.0, meas_noise_std, size=n_steps)
    # Forecast noise grows mildly with lead step k=1..Np
    mpc_cfg = MPCConfig(dt_ctrl=dt_ctrl)
    fcst_Q_err = rng.normal(0.0, fcst_noise_rel, size=(n_steps, mpc_cfg.Np))
    fcst_C_err = rng.normal(0.0, fcst_noise_rel, size=(n_steps, mpc_cfg.Np))

    controllers = {
        "Fixed": FixedDosingController(u_fixed=u_fixed, params=true_params),
        "Feedback_PI": FeedbackPIController(
            C_sp=0.36, Kp=12.0, Ki=14.0, u_bias=u0, dt_ctrl=dt_ctrl, params=true_params
        ),
        "MPC": RecedingHorizonMPC(model_params=model_params, cfg=mpc_cfg, u_init=u0),
    }

    records = {"time_h": t_grid, "Q_m3_h": Q, "C_in_mg_L": C_in}
    summary = {
        "scenario": {
            "T_hours": T_hours,
            "V_m3": true_params.V,
            "HRT_nominal_h": true_params.V / 1000.0,
            "tau_d_h": true_params.tau_d,
            "shock_scale": shock_scale,
            "meas_noise_std": meas_noise_std,
            "fcst_noise_rel": fcst_noise_rel,
            "k_max_true": true_params.k_max,
            "k_max_model": model_params.k_max,
            "u_fixed_mg_L": round(u_fixed, 3),
        },
        "strategies": {},
    }

    for name, ctrl in controllers.items():
        C_true = np.empty(n_steps, dtype=float)
        C_eff_out = np.empty(n_steps, dtype=float)  # Clarifier delayed effluent (true)
        C_meas = np.empty(n_steps, dtype=float)
        u_arr = np.empty(n_steps, dtype=float)
        chem_rate_kg_h = np.empty(n_steps, dtype=float)
        cum_chem_kg = np.empty(n_steps, dtype=float)

        # Internal state estimator trajectory for MPC (uses model_params)
        C_mod = np.empty(n_steps, dtype=float)

        C_true[0] = C0
        C_mod[0] = C0
        u_curr = u_fixed if name == "Fixed" else u0

        for i in range(n_steps):
            # Delayed true effluent exiting clarifier / reaching analyzer
            idx_d = max(0, i - delay_steps)
            C_eff_out[i] = C_true[idx_d]
            C_meas[i] = max(0.02, C_eff_out[i] + meas_noise[i])

            # Control update every ctrl_ratio steps
            if i % ctrl_ratio == 0:
                if name == "Fixed":
                    u_curr = ctrl.compute(C_meas[i])
                elif name == "Feedback_PI":
                    u_curr = ctrl.compute(C_meas[i])
                elif name == "MPC":
                    # Update Smith-like disturbance offset using delayed model prediction
                    ctrl.update_observer(C_meas[i], C_mod[idx_d])
                    # Construct realistic imperfect forecast over Np control steps
                    Q_fcst = np.empty(mpc_cfg.Np, dtype=float)
                    Cin_fcst = np.empty(mpc_cfg.Np, dtype=float)
                    for k in range(mpc_cfg.Np):
                        idx_f = min(n_steps - 1, i + (k + 1) * ctrl_ratio)
                        # Lead-time error growth factor (0.5 at step 1 up to 1.4 at step Np)
                        lead_fac = 0.5 + 0.9 * (k / max(1, mpc_cfg.Np - 1))
                        Q_fcst[k] = max(500.0, Q[idx_f] * (1.0 + lead_fac * fcst_Q_err[i, k]))
                        Cin_fcst[k] = max(0.5, C_in[idx_f] * (1.0 + lead_fac * fcst_C_err[i, k]))
                    u_curr = ctrl.compute(C_mod[i], Q_fcst, Cin_fcst)

            u_arr[i] = u_curr
            # Instantaneous chemical consumption rate: Q [m^3/h] * u [g/m^3] / 1000 = kg Al/h
            chem_rate_kg_h[i] = Q[i] * u_curr / 1000.0
            if i == 0:
                cum_chem_kg[i] = 0.0
            else:
                cum_chem_kg[i] = cum_chem_kg[i - 1] + 0.5 * (chem_rate_kg_h[i - 1] + chem_rate_kg_h[i]) * dt_sim

            # Advance physical plant and internal MPC state model
            if i < n_steps - 1:
                C_true[i + 1] = rk4_step(C_true[i], Q[i], C_in[i], u_curr, dt_sim, true_params)
                C_mod[i + 1] = rk4_step(C_mod[i], Q[i], C_in[i], u_curr, dt_sim, model_params)

        records[f"C_reactor_{name}"] = C_true
        records[f"C_eff_{name}"] = C_eff_out
        records[f"C_meas_{name}"] = C_meas
        records[f"u_{name}"] = u_arr
        records[f"chem_rate_{name}"] = chem_rate_kg_h
        records[f"cum_chem_{name}"] = cum_chem_kg

        # Performance evaluation metrics on true effluent C_eff_out
        exceed_mask = C_eff_out > true_params.C_limit
        exceed_hours = float(np.sum(exceed_mask) * dt_sim)
        exceed_pct = float(100.0 * np.mean(exceed_mask))
        compliance_pct = 100.0 - exceed_pct
        max_C = float(np.max(C_eff_out))
        mean_C = float(np.mean(C_eff_out))
        std_C = float(np.std(C_eff_out))
        total_chem_kg = float(cum_chem_kg[-1])
        # Total P removed (kg P)
        P_in_kg = float(np.trapezoid(Q * C_in / 1000.0, t_grid))
        P_out_kg = float(np.trapezoid(Q * C_eff_out / 1000.0, t_grid))
        P_rem_kg = P_in_kg - P_out_kg
        molar_Al_P = (total_chem_kg / 26.9815) / (P_rem_kg / 30.9738)
        # Integrated Excess Pollution (IEP): integral of max(C_eff - limit, 0) * Q [kg P exceeded]
        excess_P_kg = float(np.trapezoid(Q * np.maximum(C_eff_out - true_params.C_limit, 0.0) / 1000.0, t_grid))
        # Dosing fluctuation index (mean absolute dose step)
        du_ctrl = np.abs(np.diff(u_arr[::ctrl_ratio]))
        mean_du = float(np.mean(du_ctrl))

        summary["strategies"][name] = {
            "total_chem_kg_Al": round(total_chem_kg, 2),
            "mean_dose_mg_Al_L": round(float(np.mean(u_arr)), 3),
            "max_dose_mg_Al_L": round(float(np.max(u_arr)), 3),
            "mean_C_eff_mg_L": round(mean_C, 4),
            "std_C_eff_mg_L": round(std_C, 4),
            "max_C_eff_mg_L": round(max_C, 4),
            "exceed_hours": round(exceed_hours, 2),
            "exceed_pct": round(exceed_pct, 2),
            "compliance_pct": round(compliance_pct, 2),
            "excess_P_kg": round(excess_P_kg, 3),
            "molar_Al_to_Prem": round(molar_Al_P, 3),
            "mean_ctrl_du": round(mean_du, 3),
        }

    # Add relative comparisons vs Fixed and Feedback_PI
    s = summary["strategies"]
    summary["comparisons"] = {
        "MPC_vs_Fixed_chem_saving_pct": round(
            100.0 * (s["Fixed"]["total_chem_kg_Al"] - s["MPC"]["total_chem_kg_Al"]) / s["Fixed"]["total_chem_kg_Al"],
            2,
        ),
        "MPC_vs_PI_chem_saving_pct": round(
            100.0 * (s["Feedback_PI"]["total_chem_kg_Al"] - s["MPC"]["total_chem_kg_Al"]) / s["Feedback_PI"]["total_chem_kg_Al"],
            2,
        ),
        "PI_vs_Fixed_chem_saving_pct": round(
            100.0 * (s["Fixed"]["total_chem_kg_Al"] - s["Feedback_PI"]["total_chem_kg_Al"]) / s["Fixed"]["total_chem_kg_Al"],
            2,
        ),
    }

    return pd.DataFrame(records), summary


def main():
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    params = ReactorParams()
    df, summary = simulate_scenario(true_params=params)

    df.to_csv(out_dir / "baseline_simulation.csv", index=False)
    with open(out_dir / "baseline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== BASELINE 48-HOUR SIMULATION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
