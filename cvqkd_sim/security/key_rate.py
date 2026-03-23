"""
security/key_rate.py
====================
Secret key rate formulas for continuous-variable QKD with Gaussian modulation.

All formulas follow the covariance-matrix approach of García-Patrón & Cerf (2006)
and Navascués et al. (2006) for collective attacks, extended with the finite-size
treatment of Leverrier et al. (2010) and Jouguet et al. (2012).

Conventions
-----------
- All variances in shot-noise units (SNU), where the vacuum has V = 1.
- V_a  : Alice's modulation variance (signal only, *not* including vacuum).
- V    : Total Alice variance = V_a + 1.
- T    : Channel transmittance ∈ (0, 1].
- ξ    : Excess noise at channel input (SNU).  Trusted-device model.
- η    : Homodyne/heterodyne detector efficiency ∈ (0, 1].
- v_el : Electronic noise of Bob's detector (SNU).
- β    : Reconciliation efficiency ∈ (0, 1].  Typical value 0.95.

Key rate hierarchy (strongest → weakest, cf. Table 1 of the review):
  1. Composable against arbitrary attacks  Kε(N)
  2. Composable against collective attacks Kε_coll(N)
  3. Asymptotic collective                 K_asympt_coll

This module implements (3) directly and approximates (2) with a
simplified finite-size penalty term (Renner-style bound).
"""

from __future__ import annotations

import numpy as np
from typing import Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Entropy helper
# ─────────────────────────────────────────────────────────────────────────────

def g(x: float) -> float:
    """
    Von Neumann entropy of a single-mode bosonic thermal state with
    symplectic eigenvalue x (SNU convention, x ≥ 1 for physical states).

    g(x) = ((x+1)/2)·log₂((x+1)/2) − ((x−1)/2)·log₂((x−1)/2)

    g(1) = 0  (vacuum / pure state)
    g(x) → log₂(x) for large x  (classical limit)
    """
    x = max(float(x), 1.0)        # clamp to physical range
    a = (x + 1.0) / 2.0
    b = (x - 1.0) / 2.0
    if b < 1e-15:
        return 0.0
    return a * np.log2(a) - b * np.log2(b)


# ─────────────────────────────────────────────────────────────────────────────
# Covariance matrix machinery
# ─────────────────────────────────────────────────────────────────────────────

def covariance_params(
    V_a:       float,
    T:         float,
    xi:        float,
    eta:       float,
    v_el:      float,
    detection: str = "homodyne",
) -> Tuple[float, float, float, float]:
    """
    Compute the effective covariance matrix parameters for security analysis.

    The two-mode Gaussian state shared by Alice and Bob (in the entanglement-
    based representation) has covariance matrix of the form:

      Γ_AB = [[a·I₂,  c·σ_z],
              [c·σ_z, b·I₂ ]]

    where I₂ is the 2×2 identity, σ_z = diag(1, −1).

    Trusted-detector model: detector noise is folded into b (Eve cannot
    exploit imperfections inside Bob's lab).

    Parameters
    ----------
    See module docstring for variable definitions.

    Returns
    -------
    a        : Alice's variance V = V_a + 1.
    b        : Bob's effective variance (channel + detection noise).
    c        : Cross-correlation = √(T·(V²−1)).
    b_channel: Bob's variance from channel only (used in conditional formulae).
    """
    V         = V_a + 1.0                                 # total Alice variance
    b_channel = T * (V + xi) + (1.0 - T)                  # channel output variance
    # Detection noise referred to Bob's input (SNU)
    if detection == "homodyne":
        chi_det = (1.0 - eta + v_el) / eta
    else:                                                  # heterodyne
        chi_det = (2.0 - eta + v_el) / eta                # +1 SNU from BS vacuum
    a = V
    b = b_channel + chi_det
    c = np.sqrt(T * (V ** 2 - 1.0))
    return a, b, c, b_channel


def symplectic_eigenvalues(
    a: float, b: float, c: float
) -> Tuple[float, float]:
    """
    Symplectic eigenvalues ν₊ ≥ ν₋ ≥ 1 of Γ_AB = diag(a,b) + off-diag c.

    From Serafini (2004), for a state of the above block-diagonal form:

      2·ν±² = Δ ± √(Δ² − 4·det(Γ_AB))

    where:
      Δ          = a² + b² − 2c²
      det(Γ_AB)  = (ab − c²)²
    """
    delta   = a ** 2 + b ** 2 - 2.0 * c ** 2
    det_AB  = (a * b - c ** 2) ** 2
    disc    = max(delta ** 2 - 4.0 * det_AB, 0.0)   # numerical safety
    nu_plus  = np.sqrt((delta + np.sqrt(disc)) / 2.0)
    nu_minus = np.sqrt(max((delta - np.sqrt(disc)) / 2.0, 1.0))
    return float(nu_plus), float(nu_minus)


def conditional_eigenvalue(
    a: float,
    b: float,
    b_channel: float,
    c: float,
    detection: str = "homodyne",
) -> float:
    """
    Symplectic eigenvalue of Alice's state conditioned on Bob's measurement.

    Homodyne (measures x_B only):
      Conditional covariance = diag(V_x, V_p) with
        V_x = a − c²/b   (Schur complement: x quadrature of A given x_B)
        V_p = a           (p quadrature of A unchanged by x_B measurement)
      ν₃ = √(V_x · V_p) = √(a · (a − c²/b))

    Heterodyne (measures x_B and p_B simultaneously):
      Symmetric conditioning on both quadratures.  The extra vacuum from the
      BS is modelled by replacing b → b_channel + 1 in the Schur complement:
        ν₃ = a − c²/(b_channel + 1)
    """
    if detection == "homodyne":
        v_x = max(a - c ** 2 / b, 1e-12)    # should be ≥ 1/b in theory
        v_p = a
        nu3 = np.sqrt(v_x * v_p)
    else:
        nu3 = a - c ** 2 / (b_channel + 1.0)
    return float(max(nu3, 1.0))              # enforce physical lower bound


# ─────────────────────────────────────────────────────────────────────────────
# Information quantities
# ─────────────────────────────────────────────────────────────────────────────

def holevo_bound(
    V_a: float, T: float, xi: float,
    eta: float, v_el: float,
    detection: str = "homodyne",
) -> float:
    """
    χ(B; E) — Holevo information between Eve and Bob's raw key.

    Trusted-detector model (García-Patrón & Cerf 2006, Navascués et al. 2006):
    Eve holds the purification of the *channel output* state (before Bob's
    detection).  Bob's detection noise is trusted — it does not appear in
    the Holevo bound, only in I(A;B).

    In reverse reconciliation:

      χ(B; E) = S(E) − S(E|B) = S(AB₁) − S(A|x_B₁)

    where B₁ is the channel output mode (NO detection noise):

      S(AB₁) = g(ν₁) + g(ν₂)  [symplectic eigenvalues of Γ_{AB₁}]
      S(A|x_B₁) = g(ν₃)        [Alice's conditional entropy after homodyne]
    """
    a, _b_det, c, b_ch = covariance_params(V_a, T, xi, eta, v_el, detection)
    # Use b_channel (no detection noise) for the channel-output CM
    nu1, nu2 = symplectic_eigenvalues(a, b_ch, c)
    # Conditional eigenvalue also uses b_ch (Schur complement on channel output)
    nu3      = conditional_eigenvalue(a, b_ch, b_ch, c, detection)
    return g(nu1) + g(nu2) - g(nu3)


def mutual_information(
    V_a: float, T: float, xi: float,
    eta: float, v_el: float,
    detection: str = "homodyne",
) -> float:
    """
    I(A; B) — classical mutual information between Alice's data and Bob's
    measurement outcomes.  Uses the SNR formula for Gaussian channels.

    Homodyne (one quadrature):
      SNR = T·V_a / [T·ξ + (1−T) + (1−η+v_el)/η]
      I = ½·log₂(1 + SNR)

    Heterodyne (both quadratures, each with extra vacuum noise):
      SNR = T·V_a / [T·ξ + (1−T) + (2−η+v_el)/η]
      I = log₂(1 + SNR)   (factor 2 from 2 quadratures × ½ each)
    """
    if detection == "homodyne":
        noise = T * xi + (1.0 - T) + (1.0 - eta + v_el) / eta
        snr   = (T * V_a / noise) if noise > 1e-15 else 0.0
        return 0.5 * np.log2(1.0 + snr)
    else:
        noise = T * xi + (1.0 - T) + (2.0 - eta + v_el) / eta
        snr   = (T * V_a / noise) if noise > 1e-15 else 0.0
        return np.log2(1.0 + snr)


# ─────────────────────────────────────────────────────────────────────────────
# Key rate formulas
# ─────────────────────────────────────────────────────────────────────────────

def asymptotic_key_rate(
    V_a: float, T: float, xi: float,
    eta: float, v_el: float,
    beta: float = 0.95,
    detection: str = "homodyne",
) -> float:
    """
    Asymptotic collective-attack key rate (Devetak-Winter formula):

      K_asympt_coll = β·I(A;B) − χ(B;E)   [bits per channel use]

    Valid when the block size N → ∞ (infinite parameter estimation precision).
    This is the benchmark quantity used to compare protocols and assess the
    effect of distance and excess noise.

    Returns max(K, 0) — negative rates mean no key can be extracted.
    """
    IAB = mutual_information(V_a, T, xi, eta, v_el, detection)
    chi = holevo_bound(V_a, T, xi, eta, v_el, detection)
    return max(beta * IAB - chi, 0.0)


def finite_size_key_rate(
    V_a:       float,
    T_est:     float,
    xi_est:    float,
    eta:       float,
    v_el:      float,
    N:         int,
    n_pe:      int,
    beta:      float = 0.95,
    epsilon:   float = 1e-10,
    detection: str   = "homodyne",
) -> Tuple[float, float, float, float]:
    """
    Finite-size secret key rate with parameter estimation uncertainty.

    Two corrections are applied to the asymptotic rate:

    1. Worst-case channel parameters:
       The estimated T̂ and ξ̂ have statistical uncertainty from finite n_pe
       test pulses.  A pessimistic (T_worst, ξ_worst) within a confidence
       interval (parameterised by ε) is used for the Holevo bound, ensuring
       the key is secure with probability ≥ 1 − ε.

       σ_T ≈ √(T(1−T)/n_pe)
       σ_ξ ≈ ξ·√(2/n_pe)  +  ξ_min   (regularisation for ξ ≈ 0)

    2. Renner-style finite-size security penalty:
       The smooth min-entropy differs from the asymptotic rate by
       ≈ 7·√(log₂(2/ε) / n_key), where n_key = N − n_pe.
       (Simplified bound; the full bound from [Leverrier 2015] is tighter.)

    Parameters
    ----------
    N     : Total block size (pulses per block).
    n_pe  : Number of test pulses used for parameter estimation.
    epsilon: Overall security parameter ε.

    Returns
    -------
    (K_finite, fs_penalty, T_worst, xi_worst)
    """
    n_key   = N - n_pe
    if n_pe <= 0 or n_key <= 0:
        return 0.0, 0.0, T_est, xi_est

    # Confidence z-score for failure probability ε/2 per parameter
    z = _inverse_normal_approx(epsilon / 2)

    # Standard errors of estimators
    sigma_T  = np.sqrt(max(T_est * (1.0 - T_est), 1e-8) / n_pe)
    sigma_xi = xi_est * np.sqrt(2.0 / n_pe) + 1e-4    # minimum uncertainty floor

    # Worst-case (pessimistic) parameters
    T_worst  = max(T_est  - z * sigma_T,  1e-6)
    xi_worst =     xi_est + z * sigma_xi

    # Asymptotic rate at worst-case parameters
    K_asympt = asymptotic_key_rate(V_a, T_worst, xi_worst, eta, v_el, beta, detection)
    if K_asympt <= 0:
        return 0.0, 0.0, T_worst, xi_worst

    # Finite-size security penalty (smooth min-entropy correction)
    fs_penalty = 7.0 * np.sqrt(np.log2(2.0 / max(epsilon, 1e-300)) / n_key)
    K_finite   = max(K_asympt - fs_penalty, 0.0)

    return K_finite, float(fs_penalty), float(T_worst), float(xi_worst)


def _inverse_normal_approx(p: float) -> float:
    """
    Approximate inverse normal CDF (upper tail probability p).
    Uses scipy if available; falls back to a simple analytic approximation.
    """
    try:
        from scipy.stats import norm as _norm
        return float(_norm.ppf(1.0 - p))
    except ImportError:
        # Rational approximation (Abramowitz & Stegun 26.2.17), valid for p < 0.5
        p = np.clip(p, 1e-300, 0.5)
        t = np.sqrt(-2.0 * np.log(p))
        c = (2.515517, 0.802853, 0.010328)
        d = (1.432788, 0.189269, 0.001308)
        z = t - (c[0] + c[1]*t + c[2]*t**2) / (1 + d[0]*t + d[1]*t**2 + d[2]*t**3)
        return float(z)


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: scan key rate vs distance
# ─────────────────────────────────────────────────────────────────────────────

def key_rate_vs_distance(
    distances_km: np.ndarray,
    V_a:          float = 4.0,
    xi:           float = 0.01,
    eta:          float = 0.6,
    v_el:         float = 0.01,
    beta:         float = 0.95,
    attenuation:  float = 0.2,      # dB/km
    detection:    str   = "homodyne",
) -> np.ndarray:
    """
    Vectorised asymptotic key rate sweep over a range of distances.
    Useful for quick benchmarking without running the full event simulation.

    Returns an array of key rates (bits/channel-use) — zeros where no key
    can be extracted.
    """
    rates = np.zeros(len(distances_km))
    for i, d in enumerate(distances_km):
        T = 10 ** (-attenuation * d / 10)
        rates[i] = asymptotic_key_rate(V_a, T, xi, eta, v_el, beta, detection)
    return rates
