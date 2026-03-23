"""
core/events.py
==============
Event system for the CVQKD discrete-event simulator.

Design
------
The EventQueue is *purely lazy*: schedule() collects Event objects onto a
min-heap without executing anything.  Only when simulate() is called does the
queue drain, firing handlers in chronological order.  Handlers may return
new Event objects (dynamic chaining), which are re-inserted immediately.

Two extension points keep the architecture modular:

  Interceptors — called at *schedule-time*, before heap insertion.
                 Adversaries use these to mutate, drop, or duplicate events
                 (e.g. boosting the LO amplitude, saturating the detector).

  Listeners    — called *after* each event fires.
                 The Simulator uses one to harvest KEY_CHUNK_READY payloads
                 for statistics; others can be added for logging/debugging.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Event classification
# ─────────────────────────────────────────────────────────────────────────────

class EventType(Enum):
    # ── Protocol pipeline (one set per block) ────────────────────────
    BLOCK_PREPARE     = auto()   # Alice draws Gaussian-modulated quadratures
    BLOCK_TRANSMIT    = auto()   # Channel applies loss + excess noise
    BLOCK_DETECT      = auto()   # Bob applies homodyne / heterodyne detection
    BLOCK_PE          = auto()   # Parameter estimation from test pulses
    BLOCK_RECONCILE   = auto()   # Error reconciliation (modelled via β·I(A;B))
    BLOCK_PA          = auto()   # Privacy amplification → final key length
    KEY_CHUNK_READY   = auto()   # Terminal: secret key bits computed for block
    # ── Side-channel / adversary events ─────────────────────────────
    LO_MANIPULATED    = auto()   # Local-oscillator calibration/intensity attack
    DETECTOR_SATURATED= auto()   # Saturation / detector-blinding attack
    TROJAN_PROBE      = auto()   # Bright back-injection probe on Alice's modulators
    INTERCEPT_RESEND  = auto()   # Full intercept-and-resend on quantum channel
    # ── Meta ────────────────────────────────────────────────────────
    SIM_START         = auto()
    SIM_END           = auto()

    @property
    def is_side_channel(self) -> bool:
        return self in {
            EventType.LO_MANIPULATED,
            EventType.DETECTOR_SATURATED,
            EventType.TROJAN_PROBE,
            EventType.INTERCEPT_RESEND,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Event dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(order=True)
class Event:
    """
    A single discrete event in the simulation timeline.

    Attributes
    ----------
    time    : Simulation timestamp (seconds).  Used for heap ordering.
    seq     : Auto-assigned integer tie-breaker (FIFO within same time).
    etype   : Semantic classification (not used for ordering).
    payload : Arbitrary data passed to the handler and listeners.
              KEY_CHUNK_READY events carry a dict of block-level statistics.
    handler : Callable(Event) → Optional[List[Event]].
              Executed lazily during simulate().
              Return a list of new Events to chain the pipeline.
              Return None / empty list to end the chain.
    meta    : Free-form metadata (block_id, attack_name, …).
    """
    time:    float
    seq:     int
    etype:   EventType           = field(compare=False)
    payload: Any                 = field(compare=False, default=None)
    handler: Optional[Callable]  = field(compare=False, default=None)
    meta:    Dict[str, Any]      = field(compare=False, default_factory=dict)

    def fire(self) -> List["Event"]:
        """Execute the deferred handler and return any spawned events."""
        if self.handler is None:
            return []
        result = self.handler(self)
        return result if result is not None else []


# ─────────────────────────────────────────────────────────────────────────────
# Lazy event queue
# ─────────────────────────────────────────────────────────────────────────────

class EventQueue:
    """
    A lazy min-heap priority queue of Events.

    Workflow
    --------
    1. Call schedule() / schedule_many() to *collect* events — no computation.
    2. Call simulate() once to *execute* everything in chronological order.

    Interceptors
    ------------
    Registered via add_interceptor(fn).  fn(event) → Event | None.
    Called at schedule-time, before the event enters the heap.
    Returning None drops the event (adversary consumed it).
    Returning a modified event lets adversaries alter payloads silently.

    Listeners
    ---------
    Registered via add_listener(fn).  fn(event) → None.
    Called immediately after each event fires during simulate().
    Used for statistics collection, logging, and debugging.
    """

    def __init__(self) -> None:
        self._heap:          List               = []
        self._counter:       Any                = itertools.count()
        self._interceptors:  List[Callable]     = []
        self._listeners:     List[Callable]     = []
        self._n_dropped:     int                = 0   # events suppressed by interceptors

    # ── Scheduling (lazy — no computation here) ──────────────────────

    def schedule(self, event: Event) -> bool:
        """
        Admit *event* to the queue after running all interceptors.

        Returns True if the event was enqueued, False if it was dropped.
        """
        for intercept in self._interceptors:
            event = intercept(event)
            if event is None:
                self._n_dropped += 1
                return False          # adversary suppressed this event
        # Assign tie-breaker so dataclass comparison never falls back to payload
        event.seq = next(self._counter)
        heapq.heappush(self._heap, (event.time, event.seq, event))
        return True

    def schedule_many(self, events: List[Event]) -> None:
        """Convenience: schedule an iterable of events."""
        for ev in events:
            self.schedule(ev)

    # ── Execution ────────────────────────────────────────────────────

    def simulate(self) -> List[Event]:
        """
        Drain the heap in chronological order, executing all deferred handlers.

        Handlers may return new events, which are re-inserted into the heap
        immediately (supporting dynamic pipeline chaining).

        Returns the complete ordered list of fired events.
        """
        fired: List[Event] = []
        while self._heap:
            _, _, event = heapq.heappop(self._heap)
            new_events = event.fire()
            # Notify all listeners (statistics, logging, …)
            for listener in self._listeners:
                listener(event)
            fired.append(event)
            # Chain: re-insert any events spawned by this handler
            self.schedule_many(new_events)
        return fired

    # ── Registration ─────────────────────────────────────────────────

    def add_interceptor(self, fn: Callable) -> None:
        """Register a side-channel interceptor (schedule-time hook)."""
        self._interceptors.append(fn)

    def add_listener(self, fn: Callable) -> None:
        """Register a post-fire observer (execute-time hook)."""
        self._listeners.append(fn)

    # ── Introspection ────────────────────────────────────────────────

    def peek_time(self) -> Optional[float]:
        """Return the timestamp of the next pending event (non-destructive)."""
        return self._heap[0][0] if self._heap else None

    @property
    def n_dropped(self) -> int:
        """Number of events suppressed by interceptors so far."""
        return self._n_dropped

    def __len__(self) -> int:
        return len(self._heap)

    def __repr__(self) -> str:
        return (
            f"EventQueue(pending={len(self)}, dropped={self._n_dropped}, "
            f"interceptors={len(self._interceptors)}, "
            f"listeners={len(self._listeners)})"
        )
