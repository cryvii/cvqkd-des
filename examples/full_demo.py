"""
examples/full_demo.py
=====================
End-to-end demonstration of all four simulator goals:

  1. Benchmark secret key rate vs distance  (GG02, analytic sweep)
  2. Finite-size effects vs block size N     (multiple N values, same channel)
  3. Side-channel attacks                    (LO calibration, saturation,
                                              Trojan horse, intercept-resend)
  4. Protocol comparison                    (GG02 homodyne vs NoSwitch heterodyne)

Run:
    cd /home/claude
    python -m examples.full_demo
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from cvqkd_sim import (
    Simulator, GG02Protocol, NoSwitchProtocol,
    FiberChannel, HomodyneDetector, HeterodyneDetector,
    LOCalibrationAttack, SaturationAttack,
    TrojanHorseAttack, InterceptResendAttack,
    key_rate_vs_distance,
)

LINE = "─" * 60

# ─────────────────────────────────────────────────────────────────
# Shared channel parameters
# ─────────────────────────────────────────────────────────────────
ETA   = 0.85    # detector efficiency (high-perf InGaAs PIN, e.g. Jouguet 2013)
V_EL  = 0.005   # electronic noise (SNU)
BETA  = 0.95    # reconciliation efficiency
XI    = 0.01    # excess noise (SNU)
V_A   = 4.0     # Alice's modulation variance

sep = lambda title: print(f"\n{LINE}\n  {title}\n{LINE}")


# ═════════════════════════════════════════════════════════════════
# 1. Key rate vs distance  (analytic, no full simulation)
# ═════════════════════════════════════════════════════════════════

def demo_distance_sweep():
    sep("Goal 1 — Key rate vs distance (asymptotic)")
    distances = np.arange(0, 201, 5, dtype=float)
    K_hom = key_rate_vs_distance(
        distances, V_a=V_A, xi=XI, eta=ETA, v_el=V_EL,
        beta=BETA, detection="homodyne",
    )
    K_het = key_rate_vs_distance(
        distances, V_a=V_A, xi=XI, eta=ETA, v_el=V_EL,
        beta=BETA, detection="heterodyne",
    )

    max_d_hom = distances[K_hom > 0].max() if np.any(K_hom > 0) else 0
    max_d_het = distances[K_het > 0].max() if np.any(K_het > 0) else 0

    print(f"  GG02 homodyne  — max secure distance: {max_d_hom:.0f} km")
    print(f"  NoSwitch hetero — max secure distance: {max_d_het:.0f} km")

    # Print a mini table
    cols = [0, 10, 20, 30, 40, 50, 75, 100, 125, 150]
    print(f"\n  {'d(km)':>6}  {'K_hom (b/use)':>14}  {'K_het (b/use)':>14}")
    print(f"  {'─'*6}  {'─'*14}  {'─'*14}")
    for d in cols:
        i = int(d // 5)
        kh = K_hom[i] if i < len(K_hom) else 0.0
        ke = K_het[i] if i < len(K_het) else 0.0
        print(f"  {d:>6}  {kh:>14.4e}  {ke:>14.4e}")

    return distances, K_hom, K_het


# ═════════════════════════════════════════════════════════════════
# 2. Finite-size effects
# ═════════════════════════════════════════════════════════════════

def demo_finite_size():
    sep("Goal 2 — Finite-size effects (N sweep, d=10 km)")
    channel   = FiberChannel(distance_km=10, excess_noise_snu=XI)
    detector  = HomodyneDetector(efficiency=ETA, electronic_noise=V_EL)
    n_blocks  = 5

    block_sizes = [10_000, 50_000, 200_000, 1_000_000]
    print(f"\n  {'N':>10}  {'Mean K_fs':>12}  {'Mean FS penalty':>16}  "
          f"{'Mean K_asympt':>14}")
    print(f"  {'─'*10}  {'─'*12}  {'─'*16}  {'─'*14}")

    results_by_N = {}
    for N in block_sizes:
        proto  = GG02Protocol(
            N=N, V_a=V_A, beta=BETA, n_pe_fraction=0.5,
            detector=detector, security="finite_size",
        )
        proto_asym = GG02Protocol(
            N=N, V_a=V_A, beta=BETA, n_pe_fraction=0.5,
            detector=detector, security="asymptotic",
        )
        sim   = Simulator(proto,      channel, n_blocks=n_blocks, seed=42)
        sim_a = Simulator(proto_asym, channel, n_blocks=n_blocks, seed=42)
        r     = sim.simulate()
        r_a   = sim_a.simulate()
        results_by_N[N] = r

        K_fs   = r.mean_key_rate
        fs_pen = r.finite_size_array.mean()
        K_asym = r_a.mean_key_rate
        print(f"  {N:>10,}  {K_fs:>12.4e}  {fs_pen:>16.4e}  {K_asym:>14.4e}")

    return results_by_N


# ═════════════════════════════════════════════════════════════════
# 3. Side-channel attacks
# ═════════════════════════════════════════════════════════════════

def demo_attacks():
    sep("Goal 3 — Side-channel attacks (d=10 km, N=200 000)")
    channel  = FiberChannel(distance_km=10, excess_noise_snu=XI)
    detector = HomodyneDetector(efficiency=ETA, electronic_noise=V_EL)
    n_blocks = 5
    N        = 200_000

    scenarios = [
        ("No attack (baseline)",         []),
        ("LO calibration (gain=1.5)",     [LOCalibrationAttack(lo_gain=1.5)]),
        ("LO calibration + monitoring",   [LOCalibrationAttack(lo_gain=1.5,
                                              monitoring=True, p_detect=0.95)]),
        ("Detector saturation (5 SNU)",   [SaturationAttack(saturation_level=5.0,
                                              attack_fraction=1.0)]),
        ("Trojan horse (no CM)",          [TrojanHorseAttack(probe_intensity_snr=100,
                                              back_reflectivity=1e-3,
                                              countermeasure_db=0)]),
        ("Trojan horse (60 dB isolator)", [TrojanHorseAttack(probe_intensity_snr=100,
                                              back_reflectivity=1e-3,
                                              countermeasure_db=60)]),
        ("Intercept-resend (full)",       [InterceptResendAttack(intercept_fraction=1.0)]),
        ("Intercept-resend (10%)",        [InterceptResendAttack(intercept_fraction=0.1)]),
    ]

    print(f"\n  {'Scenario':<38} {'Mean K (b/use)':>14}  {'Secure blk':>10}  "
          f"{'Dropped':>7}")
    print(f"  {'─'*38}  {'─'*14}  {'─'*10}  {'─'*7}")

    attack_results = {}
    for name, adversaries in scenarios:
        proto = GG02Protocol(
            N=N, V_a=V_A, beta=BETA, n_pe_fraction=0.5,
            detector=detector, security="finite_size",
        )
        sim = Simulator(proto, channel, n_blocks=n_blocks, seed=0)
        for adv in adversaries:
            sim.add_adversary(adv)
        r = sim.simulate()
        attack_results[name] = r
        sec = r.n_secure_blocks
        drp = r.n_dropped
        print(f"  {name:<38}  {r.mean_key_rate:>14.4e}  {sec:>10}/{n_blocks}  {drp:>7}")

    return attack_results


# ═════════════════════════════════════════════════════════════════
# 4. Protocol comparison
# ═════════════════════════════════════════════════════════════════

def demo_protocol_comparison():
    sep("Goal 4 — Protocol comparison (finite-size, N=100 000)")
    n_blocks = 5
    N        = 100_000

    protocols = {
        "GG02 homodyne  (η=0.60)": GG02Protocol(
            N=N, V_a=V_A, beta=BETA, n_pe_fraction=0.5,
            detector=HomodyneDetector(efficiency=0.60, electronic_noise=V_EL),
            security="finite_size",
        ),
        "NoSwitch hetero (η=0.60)": NoSwitchProtocol(
            N=N, V_a=V_A, beta=BETA, n_pe_fraction=0.5,
            detector=HeterodyneDetector(efficiency=0.60, electronic_noise=V_EL),
            security="finite_size",
        ),
        "GG02 homodyne  (η=0.85)": GG02Protocol(
            N=N, V_a=V_A, beta=BETA, n_pe_fraction=0.5,
            detector=HomodyneDetector(efficiency=0.85, electronic_noise=0.005),
            security="finite_size",
        ),
        "NoSwitch hetero (η=0.85)": NoSwitchProtocol(
            N=N, V_a=V_A, beta=BETA, n_pe_fraction=0.5,
            detector=HeterodyneDetector(efficiency=0.85, electronic_noise=0.005),
            security="finite_size",
        ),
    }

    distances_km = [1, 5, 10, 15, 20]
    header = f"  {'Protocol':<28}" + "".join(f"  {d:>5}km" for d in distances_km)
    print(f"\n  Key rate (bits/use) at each distance (0 = no key)\n")
    print(header)
    print("  " + "─" * (28 + 9 * len(distances_km)))

    proto_results = {}
    for pname, proto in protocols.items():
        row = f"  {pname:<28}"
        proto_results[pname] = {}
        for d in distances_km:
            channel = FiberChannel(distance_km=d, excess_noise_snu=XI)
            # Use a fresh protocol clone for each distance
            import copy
            p2 = copy.deepcopy(proto)
            sim = Simulator(p2, channel, n_blocks=n_blocks, seed=7)
            r   = sim.simulate()
            proto_results[pname][d] = r
            row += f"  {r.mean_key_rate:>7.4f}"
        print(row)

    return proto_results


# ═════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\nCVQKD Discrete-Event Simulator — Full Demo")
    print("Based on: Diamanti & Leverrier, Entropy 17, 6072 (2015)")

    d_arr, K_hom, K_het = demo_distance_sweep()
    results_N            = demo_finite_size()
    attack_results       = demo_attacks()
    proto_results        = demo_protocol_comparison()

    print(f"\n{LINE}")
    print("  Demo complete.")
    print(LINE)
