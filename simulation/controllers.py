"""
Control Strategies for Continuous-Flow Chemical Phosphorus Removal:
    A. FixedDosingController   - Constant conservative coagulant dosing
    B. FeedbackPIController    - Conventional PI feedback on delayed effluent TP measurement
    C. RecedingHorizonMPC      - Constrained nonlinear Model Predictive Control with
                                 disturbance offset observer & imperfect influent forecast
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from model import ReactorParams, rk4_step


class FixedDosingController:
    """Strategy A: Fixed coagulant dosage (mg Al/L)."""

    def __init__(self, u_fixed: float = 6.2, params: ReactorParams = ReactorParams()):
        self.u_fixed = float(np.clip(u_fixed, params.u_min, params.u_max))
        self.params = params
        self.u_prev = self.u_fixed

    def reset(self):
        self.u_prev = self.u_fixed

    def compute(self, C_meas: float, **kwargs) -> float:
        self.u_prev = self.u_fixed
        return self.u_fixed


class FeedbackPIController:
    """
    Strategy B: Conventional Discrete Feedback PI Controller with Anti-Windup
    and Actuator Slew-Rate Constraints.
    """

    def __init__(
        self,
        C_sp: float = 0.36,
        Kp: float = 12.0,
        Ki: float = 14.0,
        u_bias: float = 3.2,
        dt_ctrl: float = 0.25,
        params: ReactorParams = ReactorParams(),
    ):
        self.C_sp = C_sp
        self.Kp = Kp
        self.Ki = Ki
        self.u_bias = u_bias
        self.dt_ctrl = dt_ctrl
        self.params = params
        self.integral = 0.0
        self.u_prev = u_bias

    def reset(self):
        self.integral = 0.0
        self.u_prev = self.u_bias

    def compute(self, C_meas: float, **kwargs) -> float:
        err = C_meas - self.C_sp  # Positive error => TP too high => increase dose
        # Candidate integral update
        integral_cand = self.integral + err * self.dt_ctrl
        u_raw = self.u_bias + self.Kp * err + self.Ki * integral_cand

        # Apply actuator bounds and slew-rate limit
        u_clamped = float(np.clip(u_raw, self.params.u_min, self.params.u_max))
        u_cmd = float(
            np.clip(
                u_clamped,
                self.u_prev - self.params.du_max,
                self.u_prev + self.params.du_max,
            )
        )

        # Conditional integration anti-windup
        if abs(u_raw - u_cmd) < 1e-6 or (err * (u_cmd - u_raw) > 0):
            self.integral = float(np.clip(integral_cand, -1.5, 2.0))

        self.u_prev = u_cmd
        return u_cmd


@dataclass
class MPCConfig:
    Np: int = 8                 # Prediction horizon (8 x 0.25 h = 2.0 h)
    Nc: int = 4                 # Control horizon (4 x 0.25 h = 1.0 h)
    dt_ctrl: float = 0.25       # Control interval (h)
    C_target: float = 0.42      # Gentle nominal operating center (mg P/L)
    C_safe: float = 0.445       # Compliance safety threshold below 0.50 mg/L
    M_ref: float = 1.5          # Reference 15-min chemical mass (kg Al) for scaling
    alpha_chem: float = 0.16    # Dimensionless weight on chemical mass consumption
    beta_safe: float = 140.0    # Dimensionless weight on safety-buffer exceedance
    beta_limit: float = 900.0   # Dimensionless weight on discharge-limit (>0.50) exceedance
    gamma_track: float = 0.35   # Gentle dimensionless tracking weight around C_target
    rho_du: float = 1.2         # Dimensionless weight on dosing rate smoothness
    alpha_obs: float = 0.35     # Disturbance offset observer gain (Smith-like correction)


class RecedingHorizonMPC:
    """
    Strategy C: Constrained Nonlinear Economic Model Predictive Control (MPC).

    Minimizes dimensionless multi-objective cost over prediction horizon Np:
        J = sum_{k=1}^{Np} [ alpha * (Q_k * u_k * dt_c / M_ref)
                           + beta_safe * max(0, (C_hat_k - C_safe)/C_lim)^2
                           + beta_limit * max(0, (C_hat_k - C_lim)/C_lim)^2
                           + gamma * ((C_hat_k - C_target)/C_lim)^2 ]
          + sum_{k=0}^{Nc-1} rho * (du_k / u_max)^2

    Uses an internal mechanistic surrogate model (optionally with plant-model mismatch
    for sensitivity testing), realistic imperfect short-term influent forecasts,
    and a filtered output-disturbance observer to compensate for model mismatch and
    hydraulic/analyzer delay.
    """

    def __init__(
        self,
        model_params: ReactorParams,
        cfg: MPCConfig = MPCConfig(),
        u_init: float = 3.2,
    ):
        self.mp = model_params
        self.cfg = cfg
        self.u_prev = u_init
        self.d_hat = 0.0  # Estimated effluent residual bias (mg P/L)
        self.u_plan = np.full(cfg.Nc, u_init, dtype=float)

    def reset(self, u_init: float = 3.2):
        self.u_prev = u_init
        self.d_hat = 0.0
        self.u_plan = np.full(self.cfg.Nc, u_init, dtype=float)

    def update_observer(self, C_meas: float, C_model_delayed: float):
        """Smith-predictor-like disturbance offset update using delayed measurement."""
        innovation = C_meas - (C_model_delayed + self.d_hat)
        self.d_hat = float(np.clip(self.d_hat + self.cfg.alpha_obs * innovation, -0.35, 0.35))

    def _predict_trajectory(
        self,
        u_seq: np.ndarray,
        C0_model: float,
        Q_fcst: np.ndarray,
        Cin_fcst: np.ndarray,
    ) -> np.ndarray:
        """Roll out internal mechanistic model over prediction horizon Np."""
        Np = self.cfg.Np
        Nc = self.cfg.Nc
        dt_sub = self.cfg.dt_ctrl / 2.0  # 7.5-min internal integration substep (fast & accurate)
        C_pred = np.empty(Np, dtype=float)
        c = C0_model
        for k in range(Np):
            u_k = u_seq[k] if k < Nc else u_seq[-1]
            q_k = Q_fcst[k]
            cin_k = Cin_fcst[k]
            c = rk4_step(c, q_k, cin_k, u_k, dt_sub, self.mp)
            c = rk4_step(c, q_k, cin_k, u_k, dt_sub, self.mp)
            C_pred[k] = c + self.d_hat
        return C_pred

    def compute(
        self,
        C0_model: float,
        Q_fcst: np.ndarray,
        Cin_fcst: np.ndarray,
    ) -> float:
        cfg = self.cfg
        mp = self.mp
        c_lim = mp.C_limit

        # Warm-start from shifted previous optimal sequence
        u_init = np.concatenate([self.u_plan[1:], [self.u_plan[-1]]])

        bounds = []
        for k in range(cfg.Nc):
            if k == 0:
                lo = max(mp.u_min, self.u_prev - mp.du_max)
                hi = min(mp.u_max, self.u_prev + mp.du_max)
            else:
                lo = max(mp.u_min, self.u_prev - (k + 1) * mp.du_max)
                hi = min(mp.u_max, self.u_prev + (k + 1) * mp.du_max)
            bounds.append((lo, hi))
        u_init = np.clip(u_init, [b[0] for b in bounds], [b[1] for b in bounds])

        def objective(u_seq: np.ndarray) -> float:
            C_pred = self._predict_trajectory(u_seq, C0_model, Q_fcst, Cin_fcst)

            # 1. Normalized chemical mass cost: Q [m^3/h] * u [g/m^3] * dt_c [h] / 1000 => kg Al
            u_full = np.concatenate([u_seq, np.full(cfg.Np - cfg.Nc, u_seq[-1])])
            chem_kg = Q_fcst * u_full * cfg.dt_ctrl / 1000.0
            j_chem = cfg.alpha_chem * float(np.sum(chem_kg / cfg.M_ref))

            # 2. Compliance safety-margin & discharge-limit barrier penalties
            safe_exc = np.maximum(C_pred - cfg.C_safe, 0.0) / c_lim
            lim_exc = np.maximum(C_pred - c_lim, 0.0) / c_lim
            j_viol = cfg.beta_safe * float(np.sum(safe_exc ** 2)) + cfg.beta_limit * float(np.sum(lim_exc ** 2))

            # 3. Mild tracking around operating center (asymmetric: slight incentive not to over-treat)
            j_track = cfg.gamma_track * float(np.sum(((C_pred - cfg.C_target) / c_lim) ** 2))

            # 4. Control smoothness + slew-rate penalty for future moves
            du = np.diff(np.concatenate([[self.u_prev], u_seq]))
            j_du = cfg.rho_du * float(np.sum((du / mp.u_max) ** 2))
            slew_excess = np.maximum(np.abs(du) - mp.du_max, 0.0)
            j_du += 50.0 * float(np.sum(slew_excess ** 2))

            return j_chem + j_viol + j_track + j_du

        res = minimize(
            objective,
            u_init,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 40, "ftol": 1e-6},
        )
        u_opt = res.x
        u_cmd = float(
            np.clip(
                u_opt[0],
                max(mp.u_min, self.u_prev - mp.du_max),
                min(mp.u_max, self.u_prev + mp.du_max),
            )
        )
        self.u_plan = u_opt.copy()
        self.u_prev = u_cmd
        return u_cmd
