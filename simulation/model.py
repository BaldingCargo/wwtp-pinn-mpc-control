"""
Continuous-Flow Chemical Phosphorus Removal Reactor Model (Simplified Teaching Surrogate).

Governing Mass Balance Equation:
    V * dC/dt = Q(t) * (C_in(t) - C(t)) - V * r(C, u)

Apparent Chemical Precipitation & Co-precipitation Kinetics:
    r(C, u) = k_max * [max(C - C_min, 0) / (K_C + max(C - C_min, 0))] * [u^n / (K_u^n + u^n)]

Units:
    - t: hours (h)
    - V: effective reactor volume (m^3), default 2000 m^3
    - Q: influent flow rate (m^3/h), nominal 1000 m^3/h (nominal HRT = 2.0 h)
    - C_in, C: influent & reactor total phosphorus (TP) concentration (mg P/L)
    - u: active aluminum coagulant dose (mg Al/L)
    - r(C, u): apparent TP removal rate (mg P / (L * h))

Model Scope & Disclaimer:
    This model is a simplified, physically interpretable lumped CSTR surrogate built
    for academic teaching and comparative control analysis. It captures mass conservation,
    nonlinear diminishing returns of alum/PAC phosphorus removal, hydraulic/analyzer lag,
    and dosing actuator bounds. It is NOT a calibrated full-scale plant model and does
    not claim direct plant-specific predictive capability without site calibration.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class ReactorParams:
    V: float = 2000.0          # Effective reactor volume (m^3)
    k_max: float = 9.5         # Max apparent TP removal rate (mg P / (L * h))
    K_C: float = 0.55          # Phosphate half-saturation constant (mg P/L)
    C_min: float = 0.08        # Irreducible colloidal/non-reactive P floor (mg P/L)
    K_u: float = 5.5           # Coagulant half-saturation dose (mg Al/L)
    n_u: float = 1.2           # Cooperative flocculation exponent (-)
    tau_d: float = 0.50        # Effluent clarifier + online analyzer lag (h)
    C_limit: float = 0.50      # Effluent TP compliance limit (mg P/L, GB 18918-2002 Grade 1A)
    u_min: float = 0.0         # Min coagulant dose (mg Al/L)
    u_max: float = 18.0        # Max coagulant dose (mg Al/L)
    du_max: float = 3.5        # Max dose change per 15-min control step (mg Al/L)


def removal_rate(C: float, u: float, p: ReactorParams) -> float:
    """Compute apparent phosphorus removal rate r(C, u) in mg P / (L * h)."""
    c_eff = max(C - p.C_min, 0.0)
    u_eff = max(u, 0.0)
    if c_eff <= 0.0 or u_eff <= 0.0:
        return 0.0
    f_c = c_eff / (p.K_C + c_eff)
    u_pow = u_eff ** p.n_u
    f_u = u_pow / (p.K_u ** p.n_u + u_pow)
    return p.k_max * f_c * f_u


def rk4_step(C: float, Q: float, C_in: float, u: float, dt: float, p: ReactorParams) -> float:
    """Advance reactor TP concentration C by dt hours using 4th-order Runge-Kutta."""
    def dCdt(c_val: float) -> float:
        return (Q / p.V) * (C_in - c_val) - removal_rate(c_val, u, p)

    k1 = dCdt(C)
    k2 = dCdt(max(C + 0.5 * dt * k1, p.C_min))
    k3 = dCdt(max(C + 0.5 * dt * k2, p.C_min))
    k4 = dCdt(max(C + dt * k3, p.C_min))
    C_next = C + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return float(max(C_next, p.C_min))


def generate_influent_profile(
    t_grid: np.ndarray,
    shock_scale: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate realistic 48-hour municipal WWTP influent flow Q(t) [m^3/h]
    and influent TP concentration C_in(t) [mg P/L] with diurnal patterns
    and two dynamic shock-load events.
    """
    rng = np.random.default_rng(seed)

    # Diurnal municipal wastewater flow (bimodal morning/evening peaks)
    Q_base = (
        1000.0
        + 160.0 * np.sin(2.0 * np.pi * (t_grid - 7.0) / 24.0)
        + 75.0 * np.sin(4.0 * np.pi * (t_grid - 9.0) / 24.0)
    )
    # Two hydraulic + pollutant shock events (e.g., industrial discharge & wet-weather first flush)
    shock1_Q = 220.0 * shock_scale * np.exp(-0.5 * ((t_grid - 14.5) / 1.6) ** 2)
    shock2_Q = 290.0 * shock_scale * np.exp(-0.5 * ((t_grid - 35.0) / 2.0) ** 2)
    Q = Q_base + shock1_Q + shock2_Q + rng.normal(0.0, 12.0, size=t_grid.shape)
    Q = np.clip(Q, 650.0, 1800.0)

    # Diurnal influent TP concentration entering chemical polishing stage (mg P/L)
    C_base = (
        2.35
        + 0.45 * np.sin(2.0 * np.pi * (t_grid - 8.0) / 24.0)
        + 0.20 * np.sin(4.0 * np.pi * (t_grid - 10.0) / 24.0)
    )
    shock1_C = 2.05 * shock_scale * np.exp(-0.5 * ((t_grid - 14.5) / 1.5) ** 2)
    shock2_C = 2.40 * shock_scale * np.exp(-0.5 * ((t_grid - 35.0) / 1.9) ** 2)
    # Add short-duration minor disturbance around t = 25.5 h
    shock3_C = 0.85 * shock_scale * np.exp(-0.5 * ((t_grid - 25.5) / 1.1) ** 2)

    # Smooth AR(1)-like natural fluctuation
    noise = rng.normal(0.0, 0.06, size=t_grid.shape)
    smooth_noise = np.convolve(noise, np.ones(5) / 5.0, mode="same")
    C_in = C_base + shock1_C + shock2_C + shock3_C + smooth_noise
    C_in = np.clip(C_in, 1.0, 7.5)

    return Q, C_in


def steady_state_dose_for_target(C_in: float, Q: float, C_target: float, p: ReactorParams) -> float:
    """Analytically compute steady-state dose u [mg Al/L] needed to hold reactor at C_target."""
    r_req = (Q / p.V) * (C_in - C_target)
    if r_req <= 0.0:
        return 0.0
    c_eff = max(C_target - p.C_min, 1e-6)
    f_c = c_eff / (p.K_C + c_eff)
    frac = r_req / (p.k_max * f_c)
    if frac >= 0.99:
        return p.u_max
    u_pow = (p.K_u ** p.n_u) * frac / (1.0 - frac)
    return float(np.clip(u_pow ** (1.0 / p.n_u), p.u_min, p.u_max))
