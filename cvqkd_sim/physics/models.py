"""
physics/models.py
=================
Physical objects manipulated by event handlers.

BlockData
---------
A mutable container that accumulates per-pulse quadrature arrays as the block
travels through the prepare → transmit → detect → PE → reconcile → PA pipeline.
All numpy arrays are allocated lazily inside the BLOCK_PREPARE handler.

Channels
--------
FiberChannel  — exponential attenuation + Gaussian excess noise.
FreeSpaceChannel — additional pointing-loss and atmospheric turbulence model.

Both expose:
  transmit_block(x_alice, p_alice) → (x_recv, p_recv)  [vectorised numpy]

Detectors
---------
HomodyneDetector  — random quadrature switching (GG02 / BB84-style).
HeterodyneDetector — simultaneous measurement of both quadratures (no-switching).

Both expose:
  measure(x_recv, p_recv) → MeasurementResult
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Block container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BlockData:
    """
    Mutable state container for a single block of N pulses.

    Fields are populated incrementally by each event handler.
    The block travels through the pipeline stages:

      PREPARE  → x_alice, p_alice, test_mask populated
      TRANSMIT → x_received, p_received populated
      DETECT   → y_bob (+ quad_choices for homodyne) populated
      PE       → T_est, xi_est populated
      RECONCILE→ IAB populated
      PA       → key_rate, key_bits, chi_BE, fs_penalty populated
    """
    block_id:       int
    N:              int            # block size (number of pulses)

    # ── Alice's prepared quadratures (SNU) ──────────────────────────
    x_alice:        Optional[np.ndarray] = None
    p_alice:        Optional[np.ndarray] = None

    # ── Channel output (before detection) ───────────────────────────
    x_received:     Optional[np.ndarray] = None
    p_received:     Optional[np.ndarray] = None
    T_true:         float                = 1.0    # true channel transmittance
    xi_true:        float                = 0.0    # true excess noise (SNU)

    # ── Bob's measurement results ────────────────────────────────────
    # Homodyne: y_bob is the single measured quadrature per pulse;
    #           quad_choices[i] = 0 (x) or 1 (p) tells which was measured.
    # Heterodyne: y_x_bob and y_p_bob carry both quadratures.
    y_bob:          Optional[np.ndarray] = None   # homodyne
    quad_choices:   Optional[np.ndarray] = None   # homodyne: 0=x, 1=p
    y_x_bob:        Optional[np.ndarray] = None   # heterodyne x
    y_p_bob:        Optional[np.ndarray] = None   # heterodyne p

    # ── Test-pulse mask ──────────────────────────────────────────────
    test_mask:      Optional[np.ndarray] = None   # True = PE pulse

    # ── Side-channel modifications ───────────────────────────────────
    lo_gain:        float = 1.0      # LO amplitude scale applied by adversary
    trojan_info:    float = 0.0      # bits leaked via Trojan-horse probe

    # ── Parameter estimation results ─────────────────────────────────
    T_est:          float = 0.0
    xi_est:         float = 0.0

    # ── Post-processing results ──────────────────────────────────────
    IAB:            float = 0.0
    chi_BE:         float = 0.0
    key_rate:       float = 0.0      # bits per channel use
    key_bits:       int   = 0        # final secret key bits for this block
    fs_penalty:     float = 0.0      # finite-size correction term

    @property
    def n_pe(self) -> int:
        return int(self.test_mask.sum()) if self.test_mask is not None else 0

    @property
    def n_key(self) -> int:
        return self.N - self.n_pe


# ─────────────────────────────────────────────────────────────────────────────
# Channels
# ─────────────────────────────────────────────────────────────────────────────

class FiberChannel:
    """
    Single-mode bosonic channel over optical fiber.

    The channel model is a beamsplitter of transmittance T followed by
    injection of excess thermal noise ξ (in shot-noise units, referred to
    the channel input):

      x_out = √T · x_in  +  √(T·ξ + 1−T) · N(0,1)

    where the noise variance T·ξ + 1−T decomposes into:
      (1−T)  — vacuum fluctuations entering the unused beamsplitter port (loss)
      T·ξ    — excess noise injected by Eve or by technical imperfections

    Parameters
    ----------
    distance_km          : Fiber length.
    attenuation_db_per_km: Standard telecom fiber ≈ 0.2 dB/km at 1550 nm.
    excess_noise_snu     : Excess noise ξ at channel input (SNU).
    index_of_refraction  : Used to compute propagation delay.
    """

    def __init__(
        self,
        distance_km:           float = 50.0,
        attenuation_db_per_km: float = 0.2,
        excess_noise_snu:      float = 0.01,
        index_of_refraction:   float = 1.468,
    ) -> None:
        self.distance_km           = distance_km
        self.attenuation_db_per_km = attenuation_db_per_km
        self.excess_noise          = excess_noise_snu
        self.n_fiber               = index_of_refraction

    @property
    def transmittance(self) -> float:
        """T = 10^(−α·d / 10) where α is in dB/km."""
        return 10 ** (-self.attenuation_db_per_km * self.distance_km / 10)

    @property
    def propagation_delay(self) -> float:
        """One-way propagation delay in seconds."""
        c = 2.998e8  # m/s
        return self.distance_km * 1e3 * self.n_fiber / c

    def transmit_block(
        self, x_alice: np.ndarray, p_alice: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Apply channel to an entire block (vectorised).

        Noise variance per quadrature:
          σ² = T·ξ + (1−T)
        """
        T   = self.transmittance
        xi  = self.excess_noise
        N   = len(x_alice)
        noise_std = np.sqrt(T * xi + (1.0 - T))
        x_out = np.sqrt(T) * x_alice + noise_std * np.random.randn(N)
        p_out = np.sqrt(T) * p_alice + noise_std * np.random.randn(N)
        return x_out, p_out

    def __repr__(self) -> str:
        return (f"FiberChannel(d={self.distance_km} km, "
                f"T={self.transmittance:.4f}, ξ={self.excess_noise} SNU)")


class FreeSpaceChannel:
    """
    Free-space optical channel with geometric beam spreading and
    optionally a log-normal turbulence model (Rytov variance σ²_R).

    Transmittance is drawn from a log-normal distribution each block,
    modelling atmospheric scintillation.  The mean transmittance follows
    the geometric beam-spreading formula:

      T_geom = (r_telescope / (θ_div · d))²

    Parameters
    ----------
    distance_km     : Link distance.
    beam_divergence : Half-angle divergence in radians.
    telescope_radius: Receiver aperture radius in metres.
    rytov_variance  : Rytov variance σ²_R (0 = no turbulence).
    excess_noise_snu: Excess noise ξ (SNU).
    """

    def __init__(
        self,
        distance_km:      float = 10.0,
        beam_divergence:  float = 10e-6,    # 10 µrad
        telescope_radius: float = 0.10,     # 10 cm
        rytov_variance:   float = 0.05,
        excess_noise_snu: float = 0.01,
    ) -> None:
        self.distance_km      = distance_km
        self.beam_divergence  = beam_divergence
        self.telescope_radius = telescope_radius
        self.rytov_variance   = rytov_variance
        self.excess_noise     = excess_noise_snu

    @property
    def mean_transmittance(self) -> float:
        d = self.distance_km * 1e3
        spot_radius = self.beam_divergence * d
        T = min((self.telescope_radius / spot_radius) ** 2, 1.0)
        return T

    def sample_transmittance(self) -> float:
        """Draw a block-level transmittance from the log-normal turbulence model."""
        T_mean = self.mean_transmittance
        if self.rytov_variance <= 0 or T_mean <= 0:
            return T_mean
        # Log-normal: ln T ~ N(μ, σ²) with E[T]=T_mean, Var[ln T]=σ²_R
        sigma2 = self.rytov_variance
        mu     = np.log(T_mean) - 0.5 * sigma2
        T      = np.exp(np.random.normal(mu, np.sqrt(sigma2)))
        return float(np.clip(T, 0, 1))

    @property
    def propagation_delay(self) -> float:
        c = 2.998e8
        return self.distance_km * 1e3 / c

    def transmit_block(
        self, x_alice: np.ndarray, p_alice: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        T         = self.sample_transmittance()
        xi        = self.excess_noise
        N         = len(x_alice)
        noise_std = np.sqrt(T * xi + (1.0 - T))
        x_out     = np.sqrt(T) * x_alice + noise_std * np.random.randn(N)
        p_out     = np.sqrt(T) * p_alice + noise_std * np.random.randn(N)
        return x_out, p_out

    def __repr__(self) -> str:
        return (f"FreeSpaceChannel(d={self.distance_km} km, "
                f"T_mean={self.mean_transmittance:.4f})")


# ─────────────────────────────────────────────────────────────────────────────
# Measurement result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MeasurementResult:
    """Output of a detector's measure() call."""
    y_bob:       Optional[np.ndarray] = None   # homodyne: measured values
    quad_choices:Optional[np.ndarray] = None   # homodyne: 0=x measured, 1=p measured
    y_x_bob:     Optional[np.ndarray] = None   # heterodyne x
    y_p_bob:     Optional[np.ndarray] = None   # heterodyne p
    detector_name: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Detectors
# ─────────────────────────────────────────────────────────────────────────────

class HomodyneDetector:
    """
    Shot-noise-limited balanced homodyne detector with random quadrature switching.

    At each pulse, Bob randomly selects x or p (50/50) and measures that
    quadrature.  He later announces his choices on the public channel; Alice
    discards the non-matching half for the key, but all pulses are usable
    for parameter estimation.

    Physical model
    --------------
    After detector efficiency η and electronic noise v_el (both in SNU):

      y = √η · s  +  √(1−η) · N(0,1)  +  N(0, v_el)

    where s is the signal quadrature (x or p).
    The added noise (referred to Bob's input) is:

      χ_det = (1 − η + v_el) / η

    Parameters
    ----------
    efficiency    : η ∈ (0, 1].
    electronic_noise: v_el in shot-noise units (SNU).
    """

    name = "homodyne"

    def __init__(self, efficiency: float = 0.6, electronic_noise: float = 0.01) -> None:
        if not 0 < efficiency <= 1:
            raise ValueError(f"Detector efficiency must be in (0, 1], got {efficiency}")
        self.eta   = efficiency
        self.v_el  = electronic_noise

    @property
    def added_noise(self) -> float:
        """χ_det = (1 − η + v_el) / η — detection noise referred to Bob's input."""
        return (1.0 - self.eta + self.v_el) / self.eta

    def measure(self, x_recv: np.ndarray, p_recv: np.ndarray) -> MeasurementResult:
        """
        Apply homodyne detection to a block.  Returns a MeasurementResult
        with y_bob (measured value) and quad_choices (0=x, 1=p per pulse).
        """
        N            = len(x_recv)
        quad_choices = np.random.randint(0, 2, N)   # 0 → x, 1 → p
        signal       = np.where(quad_choices == 0, x_recv, p_recv)
        noise_std    = np.sqrt(1.0 - self.eta + self.v_el)   # det noise std (un-normalised)
        y_bob        = np.sqrt(self.eta) * signal + noise_std * np.random.randn(N)
        return MeasurementResult(y_bob=y_bob, quad_choices=quad_choices,
                                 detector_name=self.name)

    def __repr__(self) -> str:
        return f"HomodyneDetector(η={self.eta}, v_el={self.v_el})"


class HeterodyneDetector:
    """
    Simultaneous (no-switching) measurement of both quadratures.

    Models a 50/50 beamsplitter + two homodyne detectors.  The beamsplitter
    introduces one additional shot-noise unit per quadrature:

      χ_det = (2 − η + v_el) / η   (includes the extra vacuum from the BS)

    This is the detection scheme used in the no-switching / heterodyne
    protocol [Weedbrook et al. 2004].

    Parameters
    ----------
    efficiency    : η ∈ (0, 1].
    electronic_noise: v_el in shot-noise units (SNU).
    """

    name = "heterodyne"

    def __init__(self, efficiency: float = 0.6, electronic_noise: float = 0.01) -> None:
        if not 0 < efficiency <= 1:
            raise ValueError(f"Detector efficiency must be in (0, 1], got {efficiency}")
        self.eta   = efficiency
        self.v_el  = electronic_noise

    @property
    def added_noise(self) -> float:
        """χ_det = (2 − η + v_el) / η — includes 1 SNU heterodyne vacuum."""
        return (2.0 - self.eta + self.v_el) / self.eta

    def measure(self, x_recv: np.ndarray, p_recv: np.ndarray) -> MeasurementResult:
        """
        Apply heterodyne detection.  Returns y_x_bob and y_p_bob.
        The extra vacuum from the 50/50 beamsplitter adds 1/η SNU per quadrature.
        """
        N         = len(x_recv)
        extra_vac = np.sqrt(1.0 / self.eta)   # √(1/η) accounts for BS vacuum
        det_std   = np.sqrt(1.0 - self.eta + self.v_el)
        y_x       = (np.sqrt(self.eta) * x_recv
                     + det_std * np.random.randn(N)
                     + extra_vac * np.random.randn(N))
        y_p       = (np.sqrt(self.eta) * p_recv
                     + det_std * np.random.randn(N)
                     + extra_vac * np.random.randn(N))
        return MeasurementResult(y_x_bob=y_x, y_p_bob=y_p, detector_name=self.name)

    def __repr__(self) -> str:
        return f"HeterodyneDetector(η={self.eta}, v_el={self.v_el})"
