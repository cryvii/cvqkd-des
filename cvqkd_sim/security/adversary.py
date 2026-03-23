"""
security/adversary.py
=====================
Side-channel attack models for practical CVQKD security analysis.

Each Adversary subclass targets a different vulnerability identified in
Section 5 of the review (Diamanti & Leverrier, Entropy 2015):

  LOCalibrationAttack  — Section 5.2: Eve manipulates the local oscillator
                         intensity to cause Bob to overestimate the shot noise,
                         thereby underestimating excess noise ξ.

  SaturationAttack     — Section 5.3: Bright-illumination of the homodyne
                         detector drives it into the nonlinear saturation
                         regime, invalidating the Gaussian noise model.

  TrojanHorseAttack    — Section 5.1: Eve back-injects bright pulses into
                         Alice's setup and recovers reflected information
                         about the modulator state.

  InterceptResend      — Textbook individual attack: Eve intercepts each
                         pulse, measures it, and resends a replacement
                         coherent state.  Introduces excess noise ξ_IR.

Architecture
------------
All adversaries follow the same pattern:

  adversary.register(queue)   → installs interceptors and/or listeners
  adversary.deregister(queue) → removes them

Interceptors run at *schedule-time*: they can mutate event payloads before
the event enters the heap, modelling attacks on the quantum channel or
local oscillator without touching the protocol logic at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from cvqkd_sim.core.events import Event, EventQueue, EventType
from cvqkd_sim.physics.models import BlockData


# ─────────────────────────────────────────────────────────────────────────────
# Base class
# ─────────────────────────────────────────────────────────────────────────────

class Adversary:
    """
    Abstract base class for side-channel adversaries.

    Subclasses implement:
      _make_interceptor() → Callable[[Event], Optional[Event]]
        Called at *schedule-time*.  May mutate, drop, or replace events.

      _make_listener()    → Optional[Callable[[Event], None]]
        Called after event fires.  Used for logging / statistics.

    An adversary may register both hooks or only one.
    """

    name: str = "AbstractAdversary"

    def register(self, queue: EventQueue) -> None:
        """Install attack hooks into *queue*."""
        interceptor = self._make_interceptor()
        if interceptor is not None:
            queue.add_interceptor(interceptor)
        listener = self._make_listener()
        if listener is not None:
            queue.add_listener(listener)
        self._on_register(queue)

    def _make_interceptor(self) -> Optional[Callable]:
        return None

    def _make_listener(self) -> Optional[Callable]:
        return None

    def _on_register(self, queue: EventQueue) -> None:
        pass

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Local-oscillator calibration attack (Section 5.2)
# ─────────────────────────────────────────────────────────────────────────────

class LOCalibrationAttack(Adversary):
    """
    Eve manipulates the local oscillator intensity to corrupt Bob's shot-noise
    calibration.

    If Eve scales the LO amplitude by a factor *lo_gain* > 1, the effective
    shot-noise reference Bob measures is inflated by lo_gain².  Bob then
    underestimates the excess noise by:

      ξ_apparent = ξ_true / lo_gain²

    This allows Eve to hide the disturbance she introduced, potentially
    extracting a key when no secure key could normally exist.

    Countermeasure modelled: a monitoring detector at the entrance of Bob's
    setup enforces |LO amplitude − target| < threshold; if violated the
    block is discarded (simulate as zero key).

    Parameters
    ----------
    lo_gain     : LO amplitude scaling factor applied by Eve (> 1 = attack).
    apply_at    : EventType at which the LO is intercepted (BLOCK_TRANSMIT).
    monitoring  : If True, Bob detects the attack with probability p_detect.
    p_detect    : Detection probability of monitoring detector (0–1).
    """

    name = "LO Calibration Attack"

    def __init__(
        self,
        lo_gain:    float = 1.5,
        apply_at:   EventType = EventType.BLOCK_TRANSMIT,
        monitoring: bool = False,
        p_detect:   float = 0.95,
    ) -> None:
        self.lo_gain    = lo_gain
        self.apply_at   = apply_at
        self.monitoring = monitoring
        self.p_detect   = p_detect
        self._n_applied = 0
        self._n_detected = 0

    def _make_interceptor(self) -> Callable:
        def intercept(event: Event) -> Optional[Event]:
            if event.etype != self.apply_at:
                return event
            # Check countermeasure
            if self.monitoring and np.random.random() < self.p_detect:
                self._n_detected += 1
                # Block discarded — return None to drop the entire event chain
                return None
            # Inject LO gain into the block payload
            block: BlockData = event.payload.get("block") if isinstance(event.payload, dict) else None
            if block is not None:
                block.lo_gain = self.lo_gain
                # The effective xi seen by Bob's parameter estimation is reduced:
                # we inject a new event that will fire a side-channel notification.
            self._n_applied += 1
            # Tag the event so the PE handler can apply the correction
            event.meta["lo_gain"] = self.lo_gain
            return event
        return intercept

    def _make_listener(self) -> Callable:
        def listen(event: Event) -> None:
            if event.etype == EventType.BLOCK_PE and event.meta.get("lo_gain", 1.0) != 1.0:
                # Notify that the attack affected this block
                pass   # statistics logged via KEY_CHUNK_READY payload
        return listen

    @property
    def stats(self) -> dict:
        return {"n_applied": self._n_applied, "n_detected": self._n_detected}

    def __repr__(self) -> str:
        return (f"LOCalibrationAttack(lo_gain={self.lo_gain}, "
                f"monitoring={self.monitoring}, p_detect={self.p_detect})")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Detector saturation / blinding attack (Section 5.3)
# ─────────────────────────────────────────────────────────────────────────────

class SaturationAttack(Adversary):
    """
    Eve illuminates Bob's detector with a bright pulse to drive it into the
    nonlinear saturation regime (Qin, Kumar & Alléaume 2013).

    In the saturated regime, Bob's measurement outcomes are clipped to
    ±saturation_level, breaking the Gaussian assumption.  The effect here
    is modelled as:
      - Bob's y_bob values are clipped to ±saturation_level.
      - The clipping introduces a bias in the variance estimate used for PE,
        causing Bob to underestimate the channel noise.

    Parameters
    ----------
    saturation_level: Clip threshold in SNU.  Typical detectors saturate
                      around 5–10 SNU for bright illumination.
    attack_fraction : Fraction of blocks subjected to the attack.
    countermeasure  : Real-time shot-noise measurement [Jouguet et al. 2015]
                      detects the saturation with probability p_detect.
    """

    name = "Detector Saturation Attack"

    def __init__(
        self,
        saturation_level: float = 5.0,
        attack_fraction:  float = 0.5,
        countermeasure:   bool  = False,
        p_detect:         float = 0.99,
    ) -> None:
        self.saturation_level = saturation_level
        self.attack_fraction  = attack_fraction
        self.countermeasure   = countermeasure
        self.p_detect         = p_detect
        self._n_applied       = 0
        self._n_detected      = 0

    def _make_interceptor(self) -> Callable:
        def intercept(event: Event) -> Optional[Event]:
            if event.etype != EventType.BLOCK_DETECT:
                return event
            if np.random.random() > self.attack_fraction:
                return event
            if self.countermeasure and np.random.random() < self.p_detect:
                self._n_detected += 1
                return None       # block aborted
            # Flag the block for saturation clipping in the detect handler
            event.meta["saturation_level"] = self.saturation_level
            self._n_applied += 1
            return event
        return intercept

    @property
    def stats(self) -> dict:
        return {"n_applied": self._n_applied, "n_detected": self._n_detected}

    def __repr__(self) -> str:
        return (f"SaturationAttack(level={self.saturation_level} SNU, "
                f"fraction={self.attack_fraction})")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Trojan-horse attack (Section 5.1)
# ─────────────────────────────────────────────────────────────────────────────

class TrojanHorseAttack(Adversary):
    """
    Eve back-injects bright probe pulses into Alice's modulator and collects
    back-reflections to learn the modulated quadrature values.

    The back-reflected power leaks information proportional to the probe
    intensity P_probe and the reflectivity r of Alice's optical components.

    The information gained per pulse is modelled as:

      I_leak ≈ ½ · log₂(1 + SNR_leak)
      SNR_leak = r · P_probe / N_noise

    where N_noise is the shot-noise floor of Eve's detector.

    This reduces the effective secret key rate by I_leak bits/use.

    Countermeasure: an optical isolator + monitoring detector at the output of
    Alice's setup.  Attenuates the probe by a factor attenuation_dB.

    Parameters
    ----------
    probe_intensity_snr : SNR of Eve's probe at Alice's modulator (linear).
    back_reflectivity   : Fraction of probe reflected back to Eve.
    countermeasure_db   : Isolation provided by Alice's countermeasure (dB).
    """

    name = "Trojan Horse Attack"

    def __init__(
        self,
        probe_intensity_snr: float = 100.0,
        back_reflectivity:   float = 1e-3,
        countermeasure_db:   float = 0.0,     # 0 = no countermeasure
    ) -> None:
        self.probe_snr         = probe_intensity_snr
        self.reflectivity      = back_reflectivity
        self.countermeasure_db = countermeasure_db
        self._total_bits_leaked = 0.0

    def _effective_leak_snr(self) -> float:
        snr = self.probe_snr * self.reflectivity
        attenuation = 10 ** (-self.countermeasure_db / 10)
        return snr * attenuation

    def _make_interceptor(self) -> Callable:
        def intercept(event: Event) -> Optional[Event]:
            if event.etype != EventType.BLOCK_PREPARE:
                return event
            snr_leak = self._effective_leak_snr()
            if snr_leak <= 0:
                return event
            bits_per_pulse = 0.5 * np.log2(1.0 + snr_leak)
            block: BlockData = event.payload.get("block") if event.payload else None
            if block is not None:
                n = block.N
                block.trojan_info = bits_per_pulse * n
                self._total_bits_leaked += block.trojan_info
            # Tag the event with the leaked information
            event.meta["trojan_bits_per_pulse"] = bits_per_pulse
            return event
        return intercept

    @property
    def total_bits_leaked(self) -> float:
        return self._total_bits_leaked

    def __repr__(self) -> str:
        return (f"TrojanHorseAttack(probe_snr={self.probe_snr}, "
                f"r={self.reflectivity}, CM={self.countermeasure_db} dB)")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Intercept-and-resend attack
# ─────────────────────────────────────────────────────────────────────────────

class InterceptResendAttack(Adversary):
    """
    Textbook individual attack: Eve intercepts each quantum signal, measures
    it with a homodyne or heterodyne detector, and resends a coherent state
    centred on her measurement outcome.

    This introduces excess noise at Bob:
      ξ_IR = (1 − T_IR) / T_IR  [for homodyne, where T_IR is Eve's beamsplitter T]

    For a full intercept-resend (T_IR = 1, Eve resends perfectly), the added
    noise is 1 SNU per quadrature (the Heisenberg-limited value).

    Eve's information is:
      I(A; E) = I(A; B) in the high-noise limit → all key bits leaked.

    This attack is modelled by boosting the channel's effective excess noise
    at the BLOCK_TRANSMIT stage.

    Parameters
    ----------
    intercept_fraction: Fraction of pulses intercepted by Eve (0–1).
    eve_detection     : 'homodyne' or 'heterodyne' for Eve's measurement.
    """

    name = "Intercept-Resend Attack"

    def __init__(
        self,
        intercept_fraction: float = 1.0,
        eve_detection:      str   = "homodyne",
    ) -> None:
        self.fraction      = intercept_fraction
        self.eve_detection = eve_detection
        self._n_applied    = 0

    def _added_noise_per_pulse(self) -> float:
        """
        Excess noise injected per intercepted pulse.
        Homodyne resend: 1 SNU (Heisenberg limit).
        Heterodyne resend: 2 SNU (both quadratures disturbed).
        """
        return 1.0 if self.eve_detection == "homodyne" else 2.0

    def _make_interceptor(self) -> Callable:
        added_xi = self._added_noise_per_pulse() * self.fraction

        def intercept(event: Event) -> Optional[Event]:
            if event.etype != EventType.BLOCK_TRANSMIT:
                return event
            # Inject extra noise to model Eve's resent pulses
            block: BlockData = event.payload.get("block") if event.payload else None
            if block is not None:
                # Store original xi_true and bump it
                block.xi_true += added_xi
            event.meta["ir_added_noise"] = added_xi
            self._n_applied += 1
            return event
        return intercept

    @property
    def stats(self) -> dict:
        return {"n_applied": self._n_applied,
                "added_noise_per_block": self._added_noise_per_pulse() * self.fraction}

    def __repr__(self) -> str:
        return (f"InterceptResendAttack(fraction={self.fraction}, "
                f"eve_det={self.eve_detection})")
