"""
Challenge (Track 5): QCS circuit-simulation cross-check of the |Z2> quench
dynamics reproduced in tracks/ed/results/20260726-102450-turner2018-scars/.

Question: does the idealized, infinite-blockade PXP approximation (used in
the ED reproduction) describe the |Z2> quench dynamics of the real,
finite-blockade Rydberg Hamiltonian

    H = Omega * sum_i X_i + V * sum_i n_i n_{i+1}      (PBC)

at large but finite V/Omega? Delta=0 in the paper's convention (detuning
couples to n_i, not Z_i) is exactly this H with no extra term -- see the
design discussion for why no compensating field is needed.

Trotterization (2nd-order symmetric):
    U(dt) = exp(-i H_drive dt/2) exp(-i H_int dt) exp(-i H_drive dt/2)

H_drive = Omega * sum_i X_i            -> rx(theta=Omega*dt) per qubit (half step)
H_int   = V * sum_i n_i n_{i+1}
        = const - (V/2) sum_i Z_i + (V/4) sum_i Z_i Z_{i+1}
                                    -> rz(theta=-V*dt) per qubit
                                       rzz(theta=(V/2)*dt) per bond (PBC)

Run with: .venv/bin/python tracks/ed/solutions/pxp_qcs_crosscheck.py [--validate|--run]
"""
import argparse
import json
import os
import time

import numpy as np
import tensorcircuit as tc

tc.set_backend("jax")

RUNDIR = os.path.join(os.path.dirname(__file__), "..", "results", "20260727-090513-challenge-pxp-scars")
RUNDIR = os.path.abspath(RUNDIR)
ED_RUNDIR = os.path.join(os.path.dirname(__file__), "..", "results", "20260726-102450-turner2018-scars")
ED_RUNDIR = os.path.abspath(ED_RUNDIR)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def checkpoint(results, name="qcs_results.json"):
    path = os.path.join(RUNDIR, name)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f)
    os.replace(tmp, path)
    log(f"checkpoint written to {name} ({', '.join(results.keys())})")


def z2_state_indices(L):
    """sites 0,2,4,... excited (bit=1)."""
    return list(range(0, L, 2))


def make_trotter_step_fn(L, Omega, V, dt):
    """Build ONE small, fixed circuit (one Trotter step) starting from an
    arbitrary input state, and JIT-compile it once. Reused every step so we
    never grow a single giant symbolic circuit across many steps (that was
    the original bug -- it made XLA choke on an enormous unrolled graph and
    got OOM-killed)."""
    def step(psi):
        c = tc.Circuit(L, inputs=psi)
        # half drive
        for i in range(L):
            c.rx(i, theta=Omega * dt)
        # full interaction
        for i in range(L):
            c.rz(i, theta=-V * dt)
        for i in range(L):
            c.rzz(i, (i + 1) % L, theta=(V / 2) * dt)
        # half drive
        for i in range(L):
            c.rx(i, theta=Omega * dt)
        return c.state()
    return tc.backend.jit(step)


def initial_state_vector(L, excited_sites):
    c = tc.Circuit(L)
    for i in excited_sites:
        c.x(i)
    return c.state()


def evolve_trotter(L, Omega, V, dt, n_steps, excited_sites):
    """Return list of statevectors (as numpy arrays) at each step, including t=0."""
    step_fn = make_trotter_step_fn(L, Omega, V, dt)
    psi = initial_state_vector(L, excited_sites)
    psis = [np.array(psi)]
    for _ in range(n_steps):
        psi = step_fn(psi)
        psis.append(np.array(psi))
    return psis


def zz_expectation(psi, L):
    """<Z_0 Z_1> from a full statevector over L qubits (computational basis)."""
    dim = psi.shape[0]
    idx = np.arange(dim)
    bit0 = (idx >> (L - 1)) & 1  # tc qubit 0 is the most-significant bit
    bit1 = (idx >> (L - 2)) & 1
    z0 = 1.0 - 2.0 * bit0
    z1 = 1.0 - 2.0 * bit1
    prob = np.abs(psi) ** 2
    return float(np.sum(prob * z0 * z1))


def entanglement_entropy(psi, L):
    La = L // 2
    Lb = L - La
    M = psi.reshape(1 << La, 1 << Lb)
    sv = np.linalg.svd(M, compute_uv=False)
    p = sv ** 2
    p = p[p > 1e-14]
    return float(-np.sum(p * np.log(p)))


def validate_small_L():
    """Compare Trotter evolution against exact matrix-exponential evolution
    at a small L, independent of the physics question -- pure correctness
    check of the Trotterization itself."""
    import scipy.linalg as sla
    import scipy.sparse as sp

    L = 8
    Omega, V = 1.0, 10.0
    dt = 0.02
    n_steps = 20
    log(f"Validation: L={L}, Omega={Omega}, V={V}, dt={dt}, {n_steps} steps")

    # exact H as a dense 2^L x 2^L matrix
    dim = 1 << L
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)

    def op_on_site(op, i, L):
        mats = [I2] * L
        mats[i] = op
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    H = np.zeros((dim, dim), dtype=complex)
    for i in range(L):
        H += Omega * op_on_site(X, i, L)
    for i in range(L):
        Zi = op_on_site(Z, i, L)
        Zj = op_on_site(Z, (i + 1) % L, L)
        n_i_n_j = 0.25 * (np.eye(dim) - Zi - Zj + Zi @ Zj)
        H += V * n_i_n_j

    excited_sites = z2_state_indices(L)
    psi0 = np.zeros(dim, dtype=complex)
    idx0 = 0
    for s in excited_sites:
        idx0 |= 1 << (L - 1 - s)  # matching tc's qubit-0-is-MSB convention
    psi0[idx0] = 1.0

    U_exact_step = sla.expm(-1j * H * dt)
    psi_exact = psi0.copy()
    exact_trace = [psi_exact.copy()]
    for _ in range(n_steps):
        psi_exact = U_exact_step @ psi_exact
        exact_trace.append(psi_exact.copy())

    psis_trotter = evolve_trotter(L, Omega, V, dt, n_steps, excited_sites)

    fidelities = []
    for j in range(n_steps + 1):
        f = np.abs(np.vdot(exact_trace[j], psis_trotter[j])) ** 2
        fidelities.append(f)
    log(f"fidelity(trotter, exact) at each step: min={min(fidelities):.8f}, "
        f"final={fidelities[-1]:.8f}")

    zz_exact = [zz_expectation(p, L) for p in exact_trace]
    zz_trotter = [zz_expectation(p, L) for p in psis_trotter]
    log(f"<ZZ> exact final: {zz_exact[-1]:.6f}, trotter final: {zz_trotter[-1]:.6f}")

    assert min(fidelities) > 0.999, "Trotter step deviates too much from exact evolution!"
    log("VALIDATION PASSED: Trotterized circuit matches exact evolution (fidelity > 0.999)")


def main_run():
    with open(os.path.join(ED_RUNDIR, "raw_results.json")) as f:
        ed_data = json.load(f)
    ed_times = ed_data["fig2"]["times"]
    ed_z2 = ed_data["fig2"]["dynamics"]["Z2"]

    L = 24
    Omega = 1.0
    V = 20.0  # large blockade strength, in units of Omega
    t_max = 25.0
    n_times = 150
    n_ent_times = 20
    dt = 0.02  # small enough that V*dt = 0.4 rad per step, safely below aliasing
    n_steps_total = int(round(t_max / dt))
    times = np.linspace(0.0, t_max, n_times)

    log(f"Run: L={L}, Omega={Omega}, V={V}, dt={dt}, t_max={t_max}, "
        f"{n_steps_total} total Trotter steps")

    results = {
        "L": L, "Omega": Omega, "V": V, "dt": dt, "t_max": t_max,
        "times": times.tolist(), "ed_comparison_times": ed_times,
        "ed_comparison_zz": ed_z2["zz"], "ed_comparison_S_times": ed_z2["S_times"],
        "ed_comparison_S": ed_z2["S"],
        "zz": [], "S_sparse": [], "S_sparse_times": [],
    }
    checkpoint(results)

    excited_sites = z2_state_indices(L)
    step_fn = make_trotter_step_fn(L, Omega, V, dt)
    psi_jax = initial_state_vector(L, excited_sites)

    ent_step_indices = set(np.unique(np.linspace(0, n_times - 1, n_ent_times).astype(int)))
    # map requested "zz sample" time-indices (0..149 over t in [0,25]) to actual
    # trotter step numbers (0..n_steps_total over the same t range)
    zz_sample_steps = np.round(times / dt).astype(int)

    psi = np.array(psi_jax)
    step = 0
    next_zz_i = 0
    t0 = time.time()
    for step in range(n_steps_total + 1):
        if step > 0:
            psi_jax = step_fn(psi_jax)
            psi = np.array(psi_jax)

        while next_zz_i < n_times and zz_sample_steps[next_zz_i] == step:
            zz_val = zz_expectation(psi, L)
            results["zz"].append(zz_val)
            if next_zz_i in ent_step_indices or step == n_steps_total:
                pass  # entanglement handled separately below by same index set
            log(f"  zz sample {next_zz_i + 1}/{n_times} (trotter step {step}, t={times[next_zz_i]:.2f}): "
                f"<ZZ>={zz_val:.4f}")
            if next_zz_i in ent_step_indices:
                S_val = entanglement_entropy(psi, L)
                results["S_sparse"].append(S_val)
                results["S_sparse_times"].append(float(times[next_zz_i]))
                log(f"    entanglement point {len(results['S_sparse'])}/{n_ent_times}: S={S_val:.4f}")
                checkpoint(results)
            next_zz_i += 1

    wall = time.time() - t0
    results["wall_total"] = wall
    checkpoint(results)
    log(f"Run complete in {wall:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.validate:
        validate_small_L()
    if args.run:
        main_run()
    if not args.validate and not args.run:
        validate_small_L()
        main_run()
