"""
core/simulator.py
=================
Top-level Simulator: the single object a user instantiates and runs.

Usage
-----
    from cvqkd_sim import Simulator, GG02Protocol, FiberChannel

    sim = Simulator(
        protocol = GG02Protocol(N=100_000, V_a=4.0, security="finite_size"),
        channel  = FiberChannel(distance_km=50),
        n_blocks = 20,
    )
    result = sim.simulate()
    print(result.summary())

Architecture
------------
The Simulator is the glue layer between the EventQueue (pure mechanism),
the Protocol (pipeline logic), and the Channel (physical layer).

  schedule_blocks() → inserts n_blocks BLOCK_PREPARE events spaced by
                      protocol.block_duration into the lazy queue.
                      Nothing is computed at this point.

  simulate()        → calls queue.simulate(), which drains the heap,
                      fires all handlers, collects KEY_CHUNK_READY payloads,
                      and builds a SimulationResult.

Adversaries
-----------
Attach any number of Adversary objects via add_adversary().  Each adversary
registers its interceptors and listeners on the queue before simulation starts.
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from cvqkd_sim.core.events import Event, EventQueue, EventType
from cvqkd_sim.protocols.gg02 import Protocol


# ─────────────────────────────────────────────────────────────────────────────
# SimulationResult
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BlockResult:
    """Statistics for a single completed block (populated from KEY_CHUNK_READY)."""
    block_id:    int
    key_rate:    float      # bits per channel use
    key_bits:    int        # total secret bits generated
    T_est:       float      # estimated transmittance
    xi_est:      float      # estimated excess noise (SNU)
    T_true:      float      # true channel transmittance
    xi_true:     float      # true channel excess noise
    IAB:         float      # mutual information I(A;B)
    chi_BE:      float      # Holevo bound χ(B;E)
    fs_penalty:  float      # finite-size correction
    lo_gain:     float      # LO attack gain (1.0 = no attack)
    trojan_info: float      # bits leaked via Trojan horse
    n_pe:        int        # test pulses used
    N:           int        # total pulses


class SimulationResult:
    """
    Aggregate results from a completed simulation run.

    Attributes
    ----------
    blocks       : Per-block statistics (List[BlockResult]).
    wall_time_s  : Real elapsed time for simulate() in seconds.
    n_dropped    : Events dropped by adversary interceptors.

    Key properties
    --------------
    total_key_bits     : Sum of key_bits over all blocks.
    mean_key_rate      : Mean key rate (bits/use) across blocks with K > 0.
    key_rate_array     : Per-block key rates as numpy array.
    T_est_array        : Per-block transmittance estimates.
    xi_est_array       : Per-block excess noise estimates.
    finite_size_array  : Per-block finite-size penalty terms.
    """

    def __init__(
        self,
        blocks:      List[BlockResult],
        wall_time_s: float = 0.0,
        n_dropped:   int   = 0,
    ) -> None:
        self.blocks      = blocks
        self.wall_time_s = wall_time_s
        self.n_dropped   = n_dropped

    # ── Aggregate metrics ─────────────────────────────────────────────

    @property
    def total_key_bits(self) -> int:
        return sum(b.key_bits for b in self.blocks)

    @property
    def mean_key_rate(self) -> float:
        rates = [b.key_rate for b in self.blocks if b.key_rate > 0]
        return float(np.mean(rates)) if rates else 0.0

    @property
    def key_rate_array(self) -> np.ndarray:
        return np.array([b.key_rate for b in self.blocks])

    @property
    def T_est_array(self) -> np.ndarray:
        return np.array([b.T_est for b in self.blocks])

    @property
    def xi_est_array(self) -> np.ndarray:
        return np.array([b.xi_est for b in self.blocks])

    @property
    def finite_size_array(self) -> np.ndarray:
        return np.array([b.fs_penalty for b in self.blocks])

    @property
    def IAB_array(self) -> np.ndarray:
        return np.array([b.IAB for b in self.blocks])

    @property
    def chi_BE_array(self) -> np.ndarray:
        return np.array([b.chi_BE for b in self.blocks])

    @property
    def n_secure_blocks(self) -> int:
        """Blocks that produced a positive key rate."""
        return sum(1 for b in self.blocks if b.key_bits > 0)

    # ── Pretty summary ────────────────────────────────────────────────

    def summary(self) -> str:
        n     = len(self.blocks)
        N     = self.blocks[0].N if self.blocks else 0
        lines = [
            "=" * 60,
            "  CVQKD Simulation Result",
            "=" * 60,
            f"  Blocks simulated      : {n}",
            f"  Pulses per block (N)  : {N:,}",
            f"  Events dropped (adv.) : {self.n_dropped}",
            f"  Wall time             : {self.wall_time_s:.2f} s",
            "",
            "  ── Key generation ──────────────────────────────",
            f"  Secure blocks         : {self.n_secure_blocks} / {n}",
            f"  Mean key rate         : {self.mean_key_rate:.4e} bits/use",
            f"  Total key bits        : {self.total_key_bits:,}",
            "",
            "  ── Channel estimates (mean ± std) ───────────────",
        ]
        if self.blocks:
            T  = self.T_est_array
            xi = self.xi_est_array
            fs = self.finite_size_array
            Kr = self.key_rate_array
            lines += [
                f"  T_est     : {T.mean():.4f} ± {T.std():.4f}  "
                f"(true: {self.blocks[0].T_true:.4f})",
                f"  ξ_est     : {xi.mean():.4f} ± {xi.std():.4f}  "
                f"(true: {self.blocks[0].xi_true:.4f})",
                f"  FS penalty: {fs.mean():.4e} ± {fs.std():.4e} bits/use",
                f"  K range   : [{Kr.min():.4e}, {Kr.max():.4e}]",
            ]
            # LO attack info
            lo_attacks = [b for b in self.blocks if b.lo_gain != 1.0]
            if lo_attacks:
                lines += [
                    "",
                    "  ── Side-channel events ─────────────────────────",
                    f"  LO-attack blocks  : {len(lo_attacks)}",
                    f"  Mean LO gain      : {np.mean([b.lo_gain for b in lo_attacks]):.2f}",
                ]
            trojan = sum(b.trojan_info for b in self.blocks)
            if trojan > 0:
                lines.append(f"  Total Trojan leak : {trojan:.2f} bits")
        lines.append("=" * 60)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"SimulationResult(blocks={len(self.blocks)}, "
                f"total_key_bits={self.total_key_bits:,}, "
                f"mean_K={self.mean_key_rate:.3e})")


# ─────────────────────────────────────────────────────────────────────────────
# Simulator
# ─────────────────────────────────────────────────────────────────────────────

class Simulator:
    """
    Lazy discrete-event CVQKD simulator.

    Parameters
    ----------
    protocol   : A Protocol subclass (GG02Protocol or NoSwitchProtocol).
    channel    : A channel object (FiberChannel or FreeSpaceChannel).
    n_blocks   : Number of blocks to simulate.
    seed       : Optional numpy random seed for reproducibility.
    verbose    : If True, print progress after each KEY_CHUNK_READY event.

    Examples
    --------
    Basic GG02 run:

        sim    = Simulator(GG02Protocol(N=50_000), FiberChannel(50), n_blocks=10)
        result = sim.simulate()
        print(result.summary())

    With an LO attack:

        from cvqkd_sim.security.adversary import LOCalibrationAttack
        sim = Simulator(GG02Protocol(), FiberChannel(30), n_blocks=10)
        sim.add_adversary(LOCalibrationAttack(lo_gain=1.5))
        result = sim.simulate()
    """

    def __init__(
        self,
        protocol:  Protocol,
        channel,
        n_blocks:  int  = 10,
        seed:      Optional[int] = None,
        verbose:   bool = False,
    ) -> None:
        self.protocol  = protocol
        self.channel   = channel
        self.n_blocks  = n_blocks
        self.seed      = seed
        self.verbose   = verbose

        self._queue     = EventQueue()
        self._adversaries = []
        self._results:  List[BlockResult] = []

    # ── Adversary registration ────────────────────────────────────────

    def add_adversary(self, adversary) -> "Simulator":
        """
        Register an adversary.  Returns self for chaining.
        Adversaries are installed on the queue in order of registration.
        """
        self._adversaries.append(adversary)
        return self

    # ── Schedule (lazy) ───────────────────────────────────────────────

    def _schedule_blocks(self) -> None:
        """
        Insert n_blocks BLOCK_PREPARE events into the queue.

        Nothing is computed here — this is the lazy collection phase.
        Blocks are spaced by protocol.block_duration seconds, so the
        simulation timeline is physically meaningful.
        """
        t0 = 0.0
        dt = self.protocol.block_duration
        for block_id in range(self.n_blocks):
            event = self.protocol.make_block_start_event(
                block_id=block_id,
                time=t0 + block_id * dt,
                channel=self.channel,
                queue=self._queue,
            )
            self._queue.schedule(event)

    # ── Statistics listener ───────────────────────────────────────────

    def _make_stats_listener(self) -> callable:
        """Return a listener that harvests KEY_CHUNK_READY payloads."""
        results = self._results
        verbose = self.verbose

        def listener(event: Event) -> None:
            if event.etype != EventType.KEY_CHUNK_READY:
                return
            p = event.payload
            if p is None:
                return
            block_result = BlockResult(
                block_id    = p["block_id"],
                key_rate    = p["key_rate"],
                key_bits    = p["key_bits"],
                T_est       = p["T_est"],
                xi_est      = p["xi_est"],
                T_true      = p["T_true"],
                xi_true     = p["xi_true"],
                IAB         = p["IAB"],
                chi_BE      = p["chi_BE"],
                fs_penalty  = p["fs_penalty"],
                lo_gain     = p.get("lo_gain", 1.0),
                trojan_info = p.get("trojan_info", 0.0),
                n_pe        = p["n_pe"],
                N           = p["N"],
            )
            results.append(block_result)
            if verbose:
                print(
                    f"  Block {block_result.block_id:3d} | "
                    f"K={block_result.key_rate:.4e} b/use | "
                    f"T_est={block_result.T_est:.4f} | "
                    f"ξ_est={block_result.xi_est:.4f} | "
                    f"key_bits={block_result.key_bits:,}"
                )
        return listener

    # ── Main entry point ──────────────────────────────────────────────

    def simulate(self) -> SimulationResult:
        """
        Execute the full simulation lazily.

        Steps
        -----
        1. Set random seed (if provided).
        2. Register adversary hooks on the queue.
        3. Register the statistics listener on the queue.
        4. schedule_blocks() — inserts n_blocks events onto the heap.
           *No computation happens yet.*
        5. queue.simulate() — drains the heap, firing all handlers in
           chronological order.  Handlers return the next event in the
           chain (PREPARE → TRANSMIT → DETECT → PE → RECONCILE → PA →
           KEY_CHUNK_READY), which is re-inserted and fired in turn.
        6. Build and return a SimulationResult from collected payloads.
        """
        if self.seed is not None:
            np.random.seed(self.seed)

        # Fresh state for re-runs
        self._queue   = EventQueue()
        self._results = []

        # Install adversaries
        for adv in self._adversaries:
            adv.register(self._queue)

        # Install statistics listener
        self._queue.add_listener(self._make_stats_listener())

        if self.verbose:
            print(f"\n[Simulator] Scheduling {self.n_blocks} blocks "
                  f"({self.n_blocks * self.protocol.N:,} total pulses) …")

        # ── Lazy scheduling: heap receives only BLOCK_PREPARE events ──
        self._schedule_blocks()

        if self.verbose:
            print(f"[Simulator] Queue loaded ({len(self._queue)} events). "
                  f"Starting simulation …\n")

        # ── Execute: drain heap, fire handlers, chain events ──────────
        t_start = _time.perf_counter()
        self._queue.simulate()
        t_end   = _time.perf_counter()

        # Sort by block_id (heap ordering is by time, which is correct,
        # but free-space channels randomise transmittance so just be safe)
        self._results.sort(key=lambda r: r.block_id)

        result = SimulationResult(
            blocks      = self._results,
            wall_time_s = t_end - t_start,
            n_dropped   = self._queue.n_dropped,
        )
        if self.verbose:
            print(f"\n[Simulator] Done in {result.wall_time_s:.2f}s")
        return result

    def __repr__(self) -> str:
        return (f"Simulator(protocol={self.protocol!r}, "
                f"n_blocks={self.n_blocks}, "
                f"adversaries={[a.name for a in self._adversaries]})")
