"""Analytical scaling theory and minimal low-dimensional effective dynamics for single-state Q-learning PGG.

Derives exact moments on the 5-overlapping-group square lattice in the saturated healthy state (S_2, n=1):
1. Immediate marginal payoff gap: Delta_pi = c * (r_max / 5 - 1) = +0.60 at r_max=8, c=1.
2. Exact 25-link interaction neighborhood:
   - self: 5 links (weight 5/25 * r_max - c)
   - 4 nearest neighbors: 2 shared groups each (weight 2/25 * r_max = 0.64)
   - 4 diagonal neighbors: 2 shared groups each (weight 2/25 * r_max = 0.64)
   - 4 axial distance-2 neighbors: 1 shared group each (weight 1/25 * r_max = 0.32)
   Leading to exact plateau payoff variance:
       Var(pi_i) = (eps/2)*(1 - eps/2) * (36 / 625) * (r_max * c)^2.
3. Exact AR(1) bootstrapping standard deviation of Q_C on the cooperative plateau:
       sigma(Q_C) = sqrt(alpha / (2*(1-gamma) - alpha*(1-gamma)^2)) * sigma(pi_i)
   and dimensionless instability parameter eta = sigma(Q_C) / Delta_pi.
4. Exact closed-form two-timescale refractory relaxation for (Q_C, Q_D) after recovery:
       lambda_C = (1 - eps/2) * alpha * (1 - gamma)
       lambda_D = (eps / 2) * alpha
   with exact timescale crossover at 1 - gamma* = (eps/2) / (1 - eps/2).
5. Minimal 3-variable stochastic effective dynamical system (Q_C, Q_D, f_C) reproducing
   the instability threshold, giant post-recovery Q-gap overshoot, and U-shaped period scaling.
"""

from __future__ import annotations

import numpy as np
from numba import njit


# Sum of squared neighbor payoff weights: 4*(2/25)^2 + 4*(2/25)^2 + 4*(1/25)^2 = 36/625
PAYOFF_VARIANCE_FACTOR = 36.0 / 625.0


def payoff_gap(r_max: float = 8.0, cost: float = 1.0) -> float:
    """Exact single-round marginal payoff advantage Delta_pi = pi(C) - pi(D) at n = 1."""
    return cost * (r_max / 5.0 - 1.0)


def payoff_std_plateau(epsilon: float = 0.01, r_max: float = 8.0, cost: float = 1.0) -> float:
    """Exact standard deviation sigma(pi_i) on the full-cooperation plateau (p_D = eps/2)."""
    p_d = 0.5 * np.asarray(epsilon, dtype=np.float64)
    var = p_d * (1.0 - p_d) * PAYOFF_VARIANCE_FACTOR * (r_max * cost) ** 2
    return np.sqrt(var)


def bootstrapping_q_std(
    alpha: float | np.ndarray,
    gamma: float | np.ndarray,
    epsilon: float | np.ndarray = 0.01,
    r_max: float = 8.0,
    cost: float = 1.0,
) -> np.ndarray:
    """Exact stationary AR(1) standard deviation of Q_C under independent neighbor exploration.

    With update Q_{t+1} = (1 - alpha*(1-gamma)) Q_t + alpha * pi_t (taken at prob 1-eps/2):
        Var(Q_C) = alpha^2 Var(pi) / (1 - (1 - alpha*(1-gamma))^2)
                 = alpha * Var(pi) / (2*(1-gamma) - alpha*(1-gamma)^2).
    """
    a = np.asarray(alpha, dtype=np.float64)
    one_minus_g = 1.0 - np.asarray(gamma, dtype=np.float64)
    sig_pi = payoff_std_plateau(epsilon=epsilon, r_max=r_max, cost=cost)
    denom = 2.0 * one_minus_g - a * (one_minus_g ** 2)
    return sig_pi * np.sqrt(a / np.maximum(1e-15, denom))


def instability_parameter(
    alpha: float | np.ndarray,
    gamma: float | np.ndarray,
    epsilon: float | np.ndarray = 0.01,
    r_max: float = 8.0,
    cost: float = 1.0,
) -> np.ndarray:
    """Dimensionless bootstrapping noise-to-gap ratio eta = sigma(Q_C) / Delta_pi."""
    return bootstrapping_q_std(alpha, gamma, epsilon=epsilon, r_max=r_max, cost=cost) / payoff_gap(r_max, cost)


def timescales(
    alpha: float | np.ndarray,
    gamma: float | np.ndarray,
    epsilon: float | np.ndarray = 0.01,
) -> dict[str, np.ndarray]:
    """Return exact relaxation rates and timescales for the two-mode plateau dynamics."""
    a = np.asarray(alpha, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    eps = np.asarray(epsilon, dtype=np.float64)
    lam_c = (1.0 - 0.5 * eps) * a * (1.0 - g)
    lam_d = 0.5 * eps * a
    tau_c = 1.0 / np.maximum(1e-15, lam_c)
    tau_d = 1.0 / np.maximum(1e-15, lam_d)
    tau_slow = np.maximum(tau_c, tau_d)
    tau_sum = tau_c + tau_d
    return {
        "lambda_c": lam_c,
        "lambda_d": lam_d,
        "tau_c": tau_c,
        "tau_d": tau_d,
        "tau_slow": tau_slow,
        "tau_sum": tau_sum,
        "rate_ratio": lam_c / np.maximum(1e-15, lam_d),
    }


def crossover_gamma(epsilon: float | np.ndarray = 0.01) -> np.ndarray:
    """Exact discount factor gamma*(eps) where lambda_C == lambda_D."""
    eps = np.asarray(epsilon, dtype=np.float64)
    return 1.0 - (0.5 * eps) / (1.0 - 0.5 * eps)


def matched_softmax_beta(epsilon: float = 0.01, r_max: float = 8.0, cost: float = 1.0) -> float:
    """Inverse temperature beta matching plateau defection rate P(D) = eps/2 at Delta_Q = Delta_pi."""
    p_d = 0.5 * epsilon
    return float(np.log((1.0 - p_d) / p_d) / payoff_gap(r_max, cost))


def refractory_gap_trajectory(
    t: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float = 0.01,
    qc_deficit_0: float = 100.0,
    qd_deficit_0: float = 100.0,
    r_max: float = 8.0,
    cost: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closed-form solution for (delta_Q_C(t), delta_Q_D(t), Q_C(t) - Q_D(t)) during recovery.

    Solves the coupled linear ODEs on the cooperative plateau (Q_C > Q_D):
        d(delta_Q_C)/dt = -lambda_C * delta_Q_C
        d(delta_Q_D)/dt = -lambda_D * delta_Q_D + gamma * lambda_D * delta_Q_C
    where delta_Q_a(t) = Q_a* - Q_a(t) >= 0 and Q_C* - Q_D* = Delta_pi.
    """
    t = np.asarray(t, dtype=np.float64)
    ts = timescales(alpha, gamma, epsilon)
    lc = float(ts["lambda_c"])
    ld = float(ts["lambda_d"])
    d_pi = payoff_gap(r_max, cost)

    dqc = qc_deficit_0 * np.exp(-lc * t)
    if abs(ld - lc) < 1e-12 * max(ld, lc):
        dqd = (qd_deficit_0 + gamma * ld * qc_deficit_0 * t) * np.exp(-ld * t)
    else:
        coeff = (gamma * ld) / (ld - lc)
        dqd = qd_deficit_0 * np.exp(-ld * t) + coeff * qc_deficit_0 * (np.exp(-lc * t) - np.exp(-ld * t))
    gap = d_pi + dqd - dqc
    return dqc, dqd, gap


def analytical_period_prediction(
    alpha: float | np.ndarray,
    gamma: float | np.ndarray,
    epsilon: float | np.ndarray = 0.01,
    c_high: float = 1.0,
    c_low: float = 1.0,
    q_drop_scale: float = 2.0,
    r_max: float = 8.0,
    cost: float = 1.0,
) -> np.ndarray:
    """Two-timescale analytical refractory-period estimate from exact gap relaxation.

    During an avalanche of duration ~ O(1 / alpha), Q_C drops by A ~ q_drop_scale / (1 - gamma)
    (bounded above by the finite collapse duration). Recovery opens a transient gap whose decay
    is governed by lambda_slow = min(lambda_C, lambda_D), crossing the nucleation threshold
    Delta_Q_trig ~ max(Delta_pi, z * sigma(Q_C)) after time:
        T_ref ~ c_low * tau_D + c_high * tau_C * log(1 + A / Delta_Q_trig).
    """
    a = np.asarray(alpha, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    eps = np.asarray(epsilon, dtype=np.float64)
    ts = timescales(a, g, eps)
    sig_q = bootstrapping_q_std(a, g, eps, r_max=r_max, cost=cost)
    d_pi = payoff_gap(r_max, cost)
    # Effective initial Q-deficit after a finite-duration avalanche scales with 1/(1-gamma)
    # relative to triggering noise scale sigma(Q_C) + Delta_pi.
    ratio = np.maximum(1.1, q_drop_scale / ((1.0 - g) * (d_pi + sig_q)))
    return c_low * ts["tau_d"] + c_high * ts["tau_c"] * np.log(ratio)


@njit
def simulate_effective_model(
    alpha: float,
    gamma: float,
    epsilon: float,
    rounds: int,
    n_eff: int = 2500,
    spatial_gain: float = 4.5,
    r_max: float = 8.0,
    cost: float = 1.0,
    block: int = 50,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimal 3-variable stochastic effective excitable model (Q_C, Q_D, u) of the S_2 oscillator.

    State variables:
      - qc: representative site cooperation value Q(S_2, C)
      - qd: representative site defection value Q(S_2, D)
      - u:  active avalanche defection fraction in [0, 0.46] (giving f_C = (1-eps)*(1-u) + eps/2)

    Coupled to a single exact microscopic AR(1) nucleation fluctuation z_t driven by the 25-link
    binomial neighbor-defection kick process (8 strong weights 2*r_max/25, 4 weak weights r_max/25):
      - On the cooperative plateau (in_burst=False), Q_C updates at rate (1-eps/2)*alpha while
        Q_D lags at rate (eps/2)*alpha -> exact two-mode relaxation (lambda_C, lambda_D).
      - Once extreme-value depressed Q_C + z_boost * z_t <= Q_D, an excitable avalanche ignites:
        defecting agents freeze Q_C (rate eps/2) and rapidly plunge Q_D (rate 1-eps/2) under
        depressed local payoffs, naturally rebounding to cooperation with a giant O(10^2)
        post-recovery Q-gap overshoot Q_C - Q_D.
    """
    np.random.seed(seed)
    n_blocks = rounds // block
    fc_trace = np.empty(n_blocks, dtype=np.float64)
    qc_trace = np.empty(n_blocks, dtype=np.float64)
    qd_trace = np.empty(n_blocks, dtype=np.float64)

    d_pi = cost * (r_max * 0.2 - 1.0)
    w_s = (2.0 / 25.0) * r_max * cost  # 0.64 at r_max=8
    w_w = (1.0 / 25.0) * r_max * cost  # 0.32 at r_max=8
    p_d = 0.5 * epsilon
    p_plat = 1.0 - p_d
    pi_plat = r_max * cost * (0.8 * p_plat + 0.2) - cost
    q_star = pi_plat / max(1e-6, 1.0 - gamma)

    qc = q_star
    qd = q_star - d_pi
    u = 0.0

    rho = 1.0 - alpha * (1.0 - gamma)
    p0_s = (1.0 - p_d) ** 8
    p0_w = (1.0 - p_d) ** 4
    mean_k = p_d * (8.0 * w_s + 4.0 * w_w)
    # Extreme-value amplification across N_eff independent 5x5 neighborhood patches (N/25 = 100 at L=50)
    z_boost = 2.05 * np.sqrt(np.log(max(10.0, float(n_eff))) / np.log(100.0))

    z = 0.0
    in_burst = False
    burst_steps = 0
    k_u = min(0.20, 0.015 * np.sqrt(alpha / 0.1))
    min_burst = max(25, int(45.0 / max(0.01, alpha)))

    for b in range(n_blocks):
        fc_acc = 0.0
        qc_acc = 0.0
        qd_acc = 0.0
        for _ in range(block):
            kick = 0.0
            if np.random.random() >= p0_s:
                kick += w_s * (1 + np.random.binomial(7, p_d))
            if np.random.random() >= p0_w:
                kick += w_w * (1 + np.random.binomial(3, p_d))
            z = rho * z - alpha * (kick - mean_k)

            gap = qc - qd
            if not in_burst:
                if gap + z_boost * z <= 0.0:
                    in_burst = True
                    burst_steps = 0
                u = max(0.0, u - k_u * u)
            else:
                burst_steps += 1
                u = u + k_u * (0.46 - u)
                if burst_steps >= min_burst and gap > d_pi * 1.5:
                    in_burst = False

            f_c = (1.0 - epsilon) * (1.0 - u) + p_d
            pi_c = r_max * cost * (0.8 * f_c + 0.2) - cost
            pi_d = pi_c - d_pi
            qmax = qc if qc >= qd else qd

            if not in_burst:
                rc = alpha * p_plat
                rd = alpha * p_d
                qc = (1.0 - rc) * qc + rc * (pi_c + gamma * qmax)
                qd = (1.0 - rd) * qd + rd * (pi_d + gamma * qmax)
            else:
                rc = alpha * p_d
                rd = alpha * p_plat
                qc = (1.0 - rc) * qc + rc * (pi_c + gamma * qmax)
                pi_d_loc = r_max * cost * (0.8 * max(0.15, f_c - 0.30) + 0.2) - cost - d_pi
                qd = (1.0 - rd) * qd + rd * (pi_d_loc + gamma * qd)

            fc_acc += f_c
            qc_acc += qc
            qd_acc += qd

        fc_trace[b] = fc_acc / block
        qc_trace[b] = qc_acc / block
        qd_trace[b] = qd_acc / block

    return fc_trace, qc_trace, qd_trace
