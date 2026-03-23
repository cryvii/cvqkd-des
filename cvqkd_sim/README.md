# CVQKD Discrete-Event Simulator

A lazy discrete-event simulator for continuous-variable quantum key distribution
(CV-QKD), based on the review by Diamanti & Leverrier, *Entropy* **17**, 6072 (2015).

---

## Architecture overview

```
EventQueue (lazy heap)
│
│  schedule_blocks()
│  ─ inserts n_blocks BLOCK_PREPARE events — nothing computed yet
│
│  simulate()
│  ─ drains heap in chronological order
│  ─ each handler fires and returns the NEXT event in the chain
│
└── Pipeline per block (6 events, fully deferred):
    BLOCK_PREPARE → BLOCK_TRANSMIT → BLOCK_DETECT
    → BLOCK_PE → BLOCK_RECONCILE → BLOCK_PA
    → KEY_CHUNK_READY  (terminal — harvested by stats listener)
```

**Interceptors** run at *schedule-time* (before heap insertion).  
**Listeners** run *after* each event fires.

Adversaries register as interceptors so they can mutate event payloads — LO gain,
saturation threshold, injected excess noise — without touching the protocol logic.

---

## Quick start

```python
from cvqkd_sim import (
    Simulator, GG02Protocol, NoSwitchProtocol,
    FiberChannel, HomodyneDetector, HeterodyneDetector,
    LOCalibrationAttack, InterceptResendAttack,
)

# ── Basic GG02 run ──────────────────────────────────────────────
sim = Simulator(
    protocol = GG02Protocol(N=200_000, V_a=4.0, security="finite_size"),
    channel  = FiberChannel(distance_km=10, excess_noise_snu=0.01),
    n_blocks = 10,
    verbose  = True,
)
result = sim.simulate()
print(result.summary())

# ── With an LO calibration attack ───────────────────────────────
sim2 = Simulator(GG02Protocol(N=200_000), FiberChannel(10), n_blocks=5)
sim2.add_adversary(LOCalibrationAttack(lo_gain=2.0, monitoring=False))
result2 = sim2.simulate()

# ── Protocol comparison ─────────────────────────────────────────
hom = Simulator(GG02Protocol(N=500_000), FiberChannel(20), n_blocks=10)
het = Simulator(NoSwitchProtocol(N=500_000), FiberChannel(20), n_blocks=10)
r_hom = hom.simulate()
r_het = het.simulate()
print(f"GG02:     {r_hom.mean_key_rate:.4e} bits/use")
print(f"NoSwitch: {r_het.mean_key_rate:.4e} bits/use")

# ── Analytic distance sweep (no full simulation) ─────────────────
import numpy as np
from cvqkd_sim import key_rate_vs_distance
d = np.arange(0, 101, 1, dtype=float)
K = key_rate_vs_distance(d, V_a=4.0, xi=0.01, eta=0.85, v_el=0.005,
                          beta=0.95, detection="homodyne")
print(f"Max secure distance: {d[K > 0].max():.0f} km")
```

---

## Module reference

### `core/events.py`
| Symbol | Description |
|--------|-------------|
| `EventType` | Enum: `BLOCK_PREPARE … BLOCK_PA`, `KEY_CHUNK_READY`, side-channel types |
| `Event` | Dataclass: `time`, `seq`, `etype`, `payload`, `handler`, `meta` |
| `EventQueue` | Lazy min-heap; `schedule()`, `simulate()`, `add_interceptor()`, `add_listener()` |

### `core/simulator.py`
| Symbol | Description |
|--------|-------------|
| `Simulator` | Top-level: `__init__(protocol, channel, n_blocks)`, `add_adversary()`, `simulate()` |
| `SimulationResult` | Aggregated output: `total_key_bits`, `mean_key_rate`, per-block arrays |
| `BlockResult` | Per-block dataclass: `key_rate`, `key_bits`, `T_est`, `xi_est`, `IAB`, `chi_BE`, … |

### `physics/models.py`
| Symbol | Description |
|--------|-------------|
| `BlockData` | Mutable container carrying quadrature arrays through the pipeline |
| `FiberChannel` | Beamsplitter + Gaussian noise; `transmit_block(x, p)` |
| `FreeSpaceChannel` | Log-normal transmittance (turbulence); `transmit_block(x, p)` |
| `HomodyneDetector` | Random switching; efficiency `η`, electronic noise `v_el` |
| `HeterodyneDetector` | Both quadratures; +1 SNU BS vacuum included |

### `security/key_rate.py`
| Symbol | Description |
|--------|-------------|
| `asymptotic_key_rate` | `β·I(A;B) − χ(B;E)` (collective attacks, N → ∞) |
| `finite_size_key_rate` | Worst-case PE parameters + Renner-style smooth min-entropy penalty |
| `holevo_bound` | Trusted-detector CM approach; uses channel-output state before detection |
| `mutual_information` | SNR formula; homodyne ½ log(1+SNR), heterodyne log(1+SNR) |
| `key_rate_vs_distance` | Vectorised analytic sweep; no simulation needed |

### `security/adversary.py`
| Adversary | Attack | Countermeasure modelled |
|-----------|--------|------------------------|
| `LOCalibrationAttack` | Scale LO amplitude → underestimate ξ | Monitoring detector, p_detect |
| `SaturationAttack` | Clip homodyne output → break Gaussian model | Real-time shot-noise monitor |
| `TrojanHorseAttack` | Back-injection → leak modulator state | Optical isolator, dB |
| `InterceptResendAttack` | Intercept + resend → inject ξ_IR = 1 SNU | — (passive, raises ξ_true) |

---

## Physical conventions

All quantities in **shot-noise units (SNU)** unless stated otherwise.

| Symbol | Meaning | Typical value |
|--------|---------|---------------|
| `V_a` | Alice's modulation variance (signal only) | 4.0 |
| `V = V_a + 1` | Total Alice variance including vacuum | 5.0 |
| `T` | Channel transmittance | 0.63 (10 km, 0.2 dB/km) |
| `ξ` | Excess noise at channel input | 0.01 |
| `η` | Detector efficiency | 0.60–0.85 |
| `v_el` | Electronic noise | 0.005–0.01 |
| `β` | Reconciliation efficiency | 0.95 |
| `ε` | Security parameter | 10⁻¹⁰ |

---

## Security model

**Asymptotic** (`security="asymptotic"`):
```
K = β · I(A;B) − χ(B;E)
```
where `χ(B;E)` is the Holevo bound computed from the **channel-output** covariance
matrix (trusted-detector model: Eve cannot access detector noise).

**Finite-size** (`security="finite_size"`):
```
K_fs = max(K_asympt(T_worst, ξ_worst) − 7√(log₂(2/ε) / n_key), 0)
```
Two corrections applied:
1. **Worst-case channel parameters**: T and ξ estimated from `n_pe` test pulses;
   a z-score confidence interval (parameterised by ε) gives pessimistic (T_worst, ξ_worst).
2. **Smooth min-entropy penalty**: simplified Renner-style bound scaling as
   `~1/√n_key`. This is conservative; the tight bound from Leverrier (2015) is tighter.

---

## Demo output

```
Goal 1 — Key rate vs distance (asymptotic, η=0.85, ξ=0.01)
  GG02 homodyne:   max distance 80 km
  NoSwitch hetero: max distance 65 km

Goal 2 — Finite-size effects (d=10 km)
  N=10,000:   K_fs ≈ 0     (FS penalty 0.58 > K_asympt 0.56)
  N=50,000:   K_fs ≈ 0.26  (penalty 0.26 vs K_asympt 0.56)
  N=200,000:  K_fs ≈ 0.40
  N=1,000,000:K_fs ≈ 0.48

Goal 3 — Side-channel attacks (d=10 km, N=200,000)
  Trojan horse (no CM): key rate reduced ~35% by information leakage
  LO + monitoring:      most blocks dropped (Eve detected)
  LO (no monitoring):   key rate unchanged (noise hidden — attack succeeds)
  IR full:              minimal effect at short distance (high SNR margin)

Goal 4 — Protocol comparison (finite-size)
  GG02 homodyne η=0.85 outperforms heterodyne at all distances
  η=0.60 protocols viable only below 5 km at N=100,000
```

---

## Known limitations and extensions

**Reconciliation model**: the LDPC step is analytical (β·I(A;B)).  
To plug in real codes: replace `_reconcile()` in `GG02Protocol` with your decoder
and set `block.IAB` to the actual decoded rate.

**LO attack fidelity**: the current model only under-estimates ξ (Bob's correction);
it does not also inject extra Eve-controlled noise.  A complete model would bump
`block.xi_true` in the transmit stage by `(lo_gain² − 1) · ξ_Eve` simultaneously.

**Composable security**: the finite-size formula here is a simplified Renner bound.
The composable bound against collective attacks (Leverrier 2015, Theorem 1) requires
computing the smooth min-entropy via semidefinite programming.

**Free-space atmosphere**: `FreeSpaceChannel` uses a scalar log-normal model.
For satellite links, extend with a time-correlated AR(1) turbulence process.

**Parallel blocks**: the event queue is single-threaded.  For large sweeps, run
multiple `Simulator` instances with `multiprocessing.Pool`.
