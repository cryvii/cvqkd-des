"""
protocols/gg02.py
=================
GG02 and NoSwitch (heterodyne) CVQKD protocol implementations.

Both protocols share the same six-stage event pipeline:

  BLOCK_PREPARE  → Alice draws N Gaussian-modulated coherent states
  BLOCK_TRANSMIT → Channel applies loss + excess noise (vectorised numpy)
  BLOCK_DETECT   → Bob applies homodyne or heterodyne detection
  BLOCK_PE       → Parameter estimation from test pulses
  BLOCK_RECONCILE→ Error reconciliation (analytical, efficiency β)
  BLOCK_PA       → Privacy amplification → final key length

The pipeline is *entirely deferred*: the BLOCK_PREPARE event is the only one
inserted by schedule_blocks().  Each handler fires, does its computation, and
returns the *next* Event in the chain — so the full cascade is lazy.

GG02Protocol (Grosshans & Grangier 2002)
-----------------------------------------
  - Alice modulates with Gaussian variance V_a in both x and p.
  - Bob randomly measures x OR p per pulse (random switching).
  - After announcement of Bob's choices, Alice discards non-matching data.
  - Reverse reconciliation: Bob's string is the reference.

NoSwitchProtocol (Weedbrook et al. 2004)
-----------------------------------------
  - Same state preparation as GG02.
  - Bob measures BOTH quadratures simultaneously (heterodyne).
  - No disclosure step needed; both quadratures usable for key.
  - Adds 1 SNU vacuum noise per quadrature vs homodyne.
"""

from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from cvqkd_sim.core.events import Event, EventType
from cvqkd_sim.physics.models import (
    BlockData, HomodyneDetector, HeterodyneDetector, MeasurementResult
)
from cvqkd_sim.security.key_rate import (
    asymptotic_key_rate, finite_size_key_rate,
    holevo_bound, mutual_information
)

if TYPE_CHECKING:
    from cvqkd_sim.core.events import EventQueue


# ─────────────────────────────────────────────────────────────────────────────
# Protocol base
# ─────────────────────────────────────────────────────────────────────────────

class Protocol(ABC):
    """
    Abstract base for CVQKD protocols.

    Subclasses must implement make_block_start_event(), which returns the
    first Event in the block pipeline (BLOCK_PREPARE).
    """

    @abstractmethod
    def make_block_start_event(
        self, block_id: int, time: float, channel, queue: "EventQueue"
    ) -> Event:
        ...

    @property
    @abstractmethod
    def block_duration(self) -> float:
        """Simulation time (seconds) between block starts."""
        ...

    @property
    @abstractmethod
    def detection_mode(self) -> str:
        """'homodyne' or 'heterodyne'."""
        ...


# ─────────────────────────────────────────────────────────────────────────────
# Helper: next-event factory
# ─────────────────────────────────────────────────────────────────────────────

def _next_event(t: float, etype: EventType, handler, meta: dict) -> Event:
    """Return an Event scheduled δ = 1 ns after t (processing delay)."""
    return Event(time=t + 1e-9, seq=0, etype=etype,
                 handler=handler, meta=meta)


# ─────────────────────────────────────────────────────────────────────────────
# GG02 protocol
# ─────────────────────────────────────────────────────────────────────────────

class GG02Protocol(Protocol):
    """
    GG02 CVQKD protocol with homodyne detection and Gaussian modulation.

    Parameters
    ----------
    N             : Block size (number of pulses per block).
    V_a           : Alice's modulation variance in SNU.
    beta          : Reconciliation efficiency (0 < β ≤ 1).
    n_pe_fraction : Fraction of pulses used for parameter estimation.
    detector      : HomodyneDetector instance (or default if None).
    rep_rate_hz   : Laser repetition rate (sets block_duration).
    security      : 'asymptotic' | 'finite_size'.
    epsilon       : Security parameter ε for finite-size analysis.
    """

    def __init__(
        self,
        N:             int   = 1_000_000,
        V_a:           float = 4.0,
        beta:          float = 0.95,
        n_pe_fraction: float = 0.5,
        detector:      HomodyneDetector = None,
        rep_rate_hz:   float = 1e6,
        security:      str   = "finite_size",
        epsilon:       float = 1e-10,
    ) -> None:
        self.N             = N
        self.V_a           = V_a
        self.beta          = beta
        self.n_pe_fraction = n_pe_fraction
        self.detector      = detector or HomodyneDetector(efficiency=0.6, electronic_noise=0.01)
        self._rep_rate     = rep_rate_hz
        self.security      = security
        self.epsilon       = epsilon

    @property
    def block_duration(self) -> float:
        return self.N / self._rep_rate

    @property
    def detection_mode(self) -> str:
        return "homodyne"

    # ── Event chain entry point ───────────────────────────────────────

    def make_block_start_event(
        self, block_id: int, time: float, channel, queue: "EventQueue"
    ) -> Event:
        """
        Return a BLOCK_PREPARE event.  This is the *only* event inserted
        into the queue by schedule_blocks(); the rest are chained lazily.
        """
        block = BlockData(block_id=block_id, N=self.N)
        meta  = {"block_id": block_id}

        def prepare_handler(event: Event):
            return self._prepare(event, block, channel, queue)

        return Event(
            time=time, seq=0,
            etype=EventType.BLOCK_PREPARE,
            payload={"block": block},
            handler=prepare_handler,
            meta=meta,
        )

    # ── Stage 1: Prepare ─────────────────────────────────────────────

    def _prepare(self, event: Event, block: BlockData, channel, queue) -> list:
        """Alice draws N Gaussian-modulated coherent states."""
        N   = self.N
        std = np.sqrt(self.V_a)

        block.x_alice = np.random.normal(0.0, std, N)
        block.p_alice = np.random.normal(0.0, std, N)

        # Assign test-pulse mask: random subset of size n_pe
        n_pe = max(int(N * self.n_pe_fraction), 100)
        idx  = np.random.choice(N, n_pe, replace=False)
        block.test_mask = np.zeros(N, dtype=bool)
        block.test_mask[idx] = True

        meta = dict(event.meta)
        return [_next_event(
            event.time, EventType.BLOCK_TRANSMIT,
            lambda ev, b=block, ch=channel: self._transmit(ev, b, ch),
            meta,
        )]

    # ── Stage 2: Transmit ─────────────────────────────────────────────

    def _transmit(self, event: Event, block: BlockData, channel) -> list:
        """Apply the quantum channel to all N pulses (vectorised)."""
        # Apply any intercept-resend noise injected by adversary
        xi_eff = block.xi_true   # may have been bumped by InterceptResendAttack
        original_xi = channel.excess_noise
        channel.excess_noise = xi_eff                  # temporarily override
        x_r, p_r = channel.transmit_block(block.x_alice, block.p_alice)
        channel.excess_noise = original_xi             # restore

        block.x_received = x_r
        block.p_received = p_r
        block.T_true     = channel.transmittance

        prop_delay = getattr(channel, "propagation_delay", 0.0)
        meta = dict(event.meta)
        meta["lo_gain"] = event.meta.get("lo_gain", 1.0)   # carry LO attack info
        return [_next_event(
            event.time + prop_delay,
            EventType.BLOCK_DETECT,
            lambda ev, b=block: self._detect(ev, b),
            meta,
        )]

    # ── Stage 3: Detect ───────────────────────────────────────────────

    def _detect(self, event: Event, block: BlockData) -> list:
        """
        Bob measures each pulse with homodyne detection (random switching).
        Applies saturation clipping if the SaturationAttack interceptor tagged
        this event with a saturation_level.
        """
        result: MeasurementResult = self.detector.measure(
            block.x_received, block.p_received
        )
        y = result.y_bob

        # Apply saturation clipping if attack is active
        sat = event.meta.get("saturation_level")
        if sat is not None:
            y = np.clip(y, -sat, sat)

        block.y_bob       = y
        block.quad_choices = result.quad_choices   # 0=x, 1=p per pulse
        # Store LO gain for PE correction
        block.lo_gain     = event.meta.get("lo_gain", 1.0)

        meta = dict(event.meta)
        return [_next_event(
            event.time, EventType.BLOCK_PE,
            lambda ev, b=block: self._pe(ev, b),
            meta,
        )]

    # ── Stage 4: Parameter estimation ────────────────────────────────

    def _pe(self, event: Event, block: BlockData) -> list:
        """
        Estimate channel transmittance T and excess noise ξ from test pulses.

        Estimators (method of moments, consistent for large n_pe):
          √T̂   = mean(x_alice[mask] · y_bob[mask]) / V_a   [for x-quadrature test pulses]
          ξ̂    = (Var[y_bob[mask]] − T̂·V_a − (1−T̂) − χ_det) / T̂

        The LO calibration attack corrupts Bob's shot-noise reference by
        lo_gain², effectively scaling the noise estimate:
          ξ_apparent = ξ_true / lo_gain²
        """
        mask      = block.test_mask
        n_pe      = mask.sum()
        V_a       = self.V_a
        chi_det   = self.detector.added_noise

        # Split test pulses by measured quadrature
        x_mask = mask & (block.quad_choices == 0)
        p_mask = mask & (block.quad_choices == 1)

        sqT_estimates = []
        if x_mask.sum() >= 50:
            sqT_x = (np.mean(block.x_alice[x_mask] * block.y_bob[x_mask]) / V_a)
            sqT_estimates.append(sqT_x)
        if p_mask.sum() >= 50:
            sqT_p = (np.mean(block.p_alice[p_mask] * block.y_bob[p_mask]) / V_a)
            sqT_estimates.append(sqT_p)

        sqT = float(np.mean(sqT_estimates)) if sqT_estimates else np.sqrt(block.T_true)
        T_est = max(sqT ** 2, 1e-6)

        # Variance estimator for excess noise
        var_y  = np.var(block.y_bob[mask])
        # LO calibration attack: Bob over-estimates shot noise by lo_gain²,
        # so he under-estimates the noise term
        lo_correction = block.lo_gain ** 2
        xi_est = max(
            (var_y / lo_correction - T_est * V_a - (1.0 - T_est) - chi_det) / T_est,
            0.0
        )

        block.T_est  = float(T_est)
        block.xi_est = float(xi_est)

        meta = dict(event.meta)
        return [_next_event(
            event.time, EventType.BLOCK_RECONCILE,
            lambda ev, b=block: self._reconcile(ev, b),
            meta,
        )]

    # ── Stage 5: Reconciliation ───────────────────────────────────────

    def _reconcile(self, event: Event, block: BlockData) -> list:
        """
        Compute the reconcilable mutual information β·I(A;B).
        Full LDPC codes are out of scope; we model reconciliation as achieving
        a fraction β of the Shannon limit (consistent with state-of-the-art
        multi-edge LDPC codes at SNR > 0.1).
        """
        block.IAB = mutual_information(
            self.V_a, block.T_est, block.xi_est,
            self.detector.eta, self.detector.v_el,
            "homodyne",
        )
        meta = dict(event.meta)
        return [_next_event(
            event.time, EventType.BLOCK_PA,
            lambda ev, b=block: self._pa(ev, b),
            meta,
        )]

    # ── Stage 6: Privacy amplification ───────────────────────────────

    def _pa(self, event: Event, block: BlockData) -> list:
        """
        Compute the final secret key length via privacy amplification.
        Returns a KEY_CHUNK_READY event carrying the block statistics.
        """
        n_pe  = block.n_pe
        n_key = block.n_key

        if self.security == "asymptotic":
            K = asymptotic_key_rate(
                self.V_a, block.T_est, block.xi_est,
                self.detector.eta, self.detector.v_el,
                self.beta, "homodyne",
            )
            fs_penalty = 0.0
        else:
            K, fs_penalty, _, _ = finite_size_key_rate(
                self.V_a, block.T_est, block.xi_est,
                self.detector.eta, self.detector.v_el,
                self.N, n_pe, self.beta, self.epsilon, "homodyne",
            )

        chi_BE = holevo_bound(
            self.V_a, block.T_est, block.xi_est,
            self.detector.eta, self.detector.v_el,
            "homodyne",
        )

        # Subtract Trojan-horse leakage if present
        if block.trojan_info > 0:
            K = max(K - block.trojan_info / max(n_key, 1), 0.0)

        block.key_rate   = float(K)
        block.key_bits   = int(K * n_key)
        block.chi_BE     = float(chi_BE)
        block.fs_penalty = float(fs_penalty)

        payload = {
            "block_id":   block.block_id,
            "key_rate":   block.key_rate,
            "key_bits":   block.key_bits,
            "T_est":      block.T_est,
            "xi_est":     block.xi_est,
            "T_true":     block.T_true,
            "xi_true":    block.xi_true,
            "IAB":        block.IAB,
            "chi_BE":     block.chi_BE,
            "fs_penalty": block.fs_penalty,
            "lo_gain":    block.lo_gain,
            "trojan_info":block.trojan_info,
            "n_pe":       n_pe,
            "N":          self.N,
        }
        return [Event(
            time=event.time + 1e-9, seq=0,
            etype=EventType.KEY_CHUNK_READY,
            payload=payload,
            handler=None,   # terminal event — no further chain
            meta={"block_id": block.block_id},
        )]

    def __repr__(self) -> str:
        return (f"GG02Protocol(N={self.N}, V_a={self.V_a}, β={self.beta}, "
                f"security={self.security}, {self.detector})")


# ─────────────────────────────────────────────────────────────────────────────
# No-switching protocol (heterodyne)
# ─────────────────────────────────────────────────────────────────────────────

class NoSwitchProtocol(GG02Protocol):
    """
    No-switching CVQKD protocol with heterodyne detection.

    Identical to GG02 except:
      - Bob uses a HeterodyneDetector to measure both x and p simultaneously.
      - No quadrature announcement step is needed.
      - Mutual information and Holevo bound use the heterodyne formulas.
      - The extra vacuum noise (1 SNU per quadrature from the BS) slightly
        reduces the SNR vs homodyne, but is compensated by measuring both
        quadratures.

    Corresponds to protocol [23] in the review, with composable security proof
    available via [24] (Leverrier 2015) for finite-size against collective attacks.

    Parameters
    ----------
    See GG02Protocol — same parameters, with a HeterodyneDetector default.
    """

    def __init__(self, detector: HeterodyneDetector = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.detector = detector or HeterodyneDetector(efficiency=0.6, electronic_noise=0.01)

    @property
    def detection_mode(self) -> str:
        return "heterodyne"

    # ── Override detection ────────────────────────────────────────────

    def _detect(self, event: Event, block: BlockData) -> list:
        result: MeasurementResult = self.detector.measure(
            block.x_received, block.p_received
        )
        sat = event.meta.get("saturation_level")
        if sat is not None:
            result.y_x_bob = np.clip(result.y_x_bob, -sat, sat)
            result.y_p_bob = np.clip(result.y_p_bob, -sat, sat)

        block.y_x_bob  = result.y_x_bob
        block.y_p_bob  = result.y_p_bob
        block.lo_gain  = event.meta.get("lo_gain", 1.0)

        meta = dict(event.meta)
        return [_next_event(
            event.time, EventType.BLOCK_PE,
            lambda ev, b=block: self._pe(ev, b),
            meta,
        )]

    # ── Override PE ───────────────────────────────────────────────────

    def _pe(self, event: Event, block: BlockData) -> list:
        mask    = block.test_mask
        V_a     = self.V_a
        chi_det = self.detector.added_noise

        sqT_x = np.mean(block.x_alice[mask] * block.y_x_bob[mask]) / V_a
        sqT_p = np.mean(block.p_alice[mask] * block.y_p_bob[mask]) / V_a
        sqT   = 0.5 * (sqT_x + sqT_p)
        T_est = max(sqT ** 2, 1e-6)

        var_y = 0.5 * (np.var(block.y_x_bob[mask]) + np.var(block.y_p_bob[mask]))
        lo_correction = block.lo_gain ** 2
        xi_est = max(
            (var_y / lo_correction - T_est * V_a - (1.0 - T_est) - chi_det) / T_est,
            0.0
        )
        block.T_est  = float(T_est)
        block.xi_est = float(xi_est)

        meta = dict(event.meta)
        return [_next_event(
            event.time, EventType.BLOCK_RECONCILE,
            lambda ev, b=block: self._reconcile(ev, b),
            meta,
        )]

    # ── Override reconciliation and PA to use heterodyne formulas ─────

    def _reconcile(self, event: Event, block: BlockData) -> list:
        block.IAB = mutual_information(
            self.V_a, block.T_est, block.xi_est,
            self.detector.eta, self.detector.v_el,
            "heterodyne",
        )
        meta = dict(event.meta)
        return [_next_event(
            event.time, EventType.BLOCK_PA,
            lambda ev, b=block: self._pa(ev, b),
            meta,
        )]

    def _pa(self, event: Event, block: BlockData) -> list:
        n_pe  = block.n_pe
        n_key = block.n_key

        if self.security == "asymptotic":
            K = asymptotic_key_rate(
                self.V_a, block.T_est, block.xi_est,
                self.detector.eta, self.detector.v_el,
                self.beta, "heterodyne",
            )
            fs_penalty = 0.0
        else:
            K, fs_penalty, _, _ = finite_size_key_rate(
                self.V_a, block.T_est, block.xi_est,
                self.detector.eta, self.detector.v_el,
                self.N, n_pe, self.beta, self.epsilon, "heterodyne",
            )

        chi_BE = holevo_bound(
            self.V_a, block.T_est, block.xi_est,
            self.detector.eta, self.detector.v_el,
            "heterodyne",
        )
        if block.trojan_info > 0:
            K = max(K - block.trojan_info / max(n_key, 1), 0.0)

        block.key_rate   = float(K)
        block.key_bits   = int(K * n_key)
        block.chi_BE     = float(chi_BE)
        block.fs_penalty = float(fs_penalty)

        payload = {
            "block_id":   block.block_id,
            "key_rate":   block.key_rate,
            "key_bits":   block.key_bits,
            "T_est":      block.T_est,
            "xi_est":     block.xi_est,
            "T_true":     block.T_true,
            "xi_true":    block.xi_true,
            "IAB":        block.IAB,
            "chi_BE":     block.chi_BE,
            "fs_penalty": block.fs_penalty,
            "lo_gain":    block.lo_gain,
            "trojan_info":block.trojan_info,
            "n_pe":       n_pe,
            "N":          self.N,
        }
        return [Event(
            time=event.time + 1e-9, seq=0,
            etype=EventType.KEY_CHUNK_READY,
            payload=payload,
            handler=None,
            meta={"block_id": block.block_id},
        )]

    def __repr__(self) -> str:
        return (f"NoSwitchProtocol(N={self.N}, V_a={self.V_a}, β={self.beta}, "
                f"security={self.security}, {self.detector})")
