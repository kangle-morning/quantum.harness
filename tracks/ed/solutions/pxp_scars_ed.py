"""
ED reproduction of Turner, Michailidis, Abanin, Serbyn, Papic,
"Quantum many-body scars", Nature Physics 14, 745 (2018), arXiv:1711.03528.

PXP model: H = sum_i P_i X_{i+1} P_{i+2} on a periodic chain of L sites
(Rydberg blockade constraint: no two adjacent excitations). QuSpin user_basis
enumerates the constrained Hilbert space directly (pre_check_state), so plain
Pauli-X operators on that basis already realize the projector-dressed PXP
Hamiltonian -- QuSpin automatically discards any transition that would land
outside the constrained space.

Run with: python3 tracks/ed/solutions/pxp_scars_ed.py
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from numba import cfunc, carray
from numba import int32 as nb_int32, uint32 as nb_uint32
from quspin.basis import user_basis
from quspin.basis.user import op_sig_32, map_sig_32, pre_check_state_sig_32
from quspin.operators import hamiltonian

L = 24
RUNDIR = os.path.join(os.path.dirname(__file__), "..", "results", "20260726-102450-turner2018-scars")
RUNDIR = os.path.abspath(RUNDIR)


def make_pxp_basis(L, **blocks):
    """Constrained PXP basis via QuSpin user_basis. blocks: k=momentum label, p=parity label
    (QuSpin label p=0 <-> physical inversion eigenvalue +1, verified against brute force)."""
    N = L
    basis_dtype = np.uint32

    @cfunc(op_sig_32, locals=dict(s=nb_int32, b=nb_uint32))
    def op(op_struct_ptr, op_str, site_ind, N, args):
        op_struct = carray(op_struct_ptr, 1)[0]
        err = 0
        site_ind = N - site_ind - 1
        s = (op_struct.state >> site_ind) & 1
        b = np.uint32(1) << site_ind
        if op_str == 120:  # x
            op_struct.state ^= b
        elif op_str == 122:  # z
            op_struct.matrix_ele *= (-1.0) ** (s + 1)
        elif op_str == 43:  # +
            if s == 1:
                op_struct.matrix_ele = 0
            else:
                op_struct.state ^= b
        elif op_str == 45:  # -
            if s == 0:
                op_struct.matrix_ele = 0
            else:
                op_struct.state ^= b
        else:
            op_struct.matrix_ele = 0
            err = -1
        return err

    op_args = np.array([], dtype=basis_dtype)

    @cfunc(pre_check_state_sig_32, locals=dict(s_shift_left=nb_uint32))
    def pre_check_state(s, N, args):
        s_shift_left = ((s << np.uint32(1)) | (s >> np.uint32(N - 1))) & ((np.uint32(1) << np.uint32(N)) - np.uint32(1))
        return (s & s_shift_left) == 0

    pre_check_state_args = np.array([], dtype=basis_dtype)

    @cfunc(map_sig_32, locals=dict(shift=nb_int32, period=nb_int32, l=nb_int32, s1=nb_uint32, s2=nb_uint32))
    def translation(x, N, sign_ptr, args):
        shift = args[0]
        period = N
        l = (shift + period) % period
        s1 = x >> np.uint32(period - l)
        s2 = (x << np.uint32(l)) & ((np.uint32(1) << np.uint32(period)) - np.uint32(1))
        return (s2 | s1)

    T_args = np.array([1], dtype=basis_dtype)

    @cfunc(map_sig_32, locals=dict(out=nb_uint32, s=nb_uint32, i=nb_int32))
    def parity(x, N, sign_ptr, args):
        out = np.uint32(0)
        s = x
        for i in range(N):
            out ^= (s & np.uint32(1))
            out <<= np.uint32(1)
            s >>= np.uint32(1)
        out >>= np.uint32(1)
        return out

    P_args = np.array([], dtype=basis_dtype)

    blocks_kw = {}
    if "k" in blocks:
        blocks_kw["kblock"] = (translation, L, blocks["k"], T_args)
    if "p" in blocks:
        blocks_kw["pblock"] = (parity, 2, blocks["p"], P_args)

    basis = user_basis(basis_dtype, N, dict(op=op, op_args=op_args),
                        allowed_ops=set("xz+-"), sps=2,
                        pre_check_state=(pre_check_state, pre_check_state_args),
                        parallel=False, **blocks_kw)
    return basis


def lucas(n):
    a, b = 2, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def checkpoint(results):
    """Write partial results to disk immediately, so a killed/interrupted run doesn't lose completed work."""
    path = os.path.join(RUNDIR, "raw_results.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f)
    os.replace(tmp, path)
    log(f"checkpoint written ({', '.join(results.keys())})")


def main():
    results = {}

    # ---------------- Fig 3 & 4: dense diag of k=0, p=0 sector ----------------
    log(f"Building k=0, p=0 symmetry sector basis for L={L}...")
    t0 = time.time()
    basis_sector = make_pxp_basis(L, k=0, p=0)
    Ns = basis_sector.Ns
    log(f"sector dimension Ns={Ns} (diagnostic: this is the block we diagonalize)")

    Xflip = [[1.0, i] for i in range(L)]
    H_sector = hamiltonian([["x", Xflip]], [], basis=basis_sector, dtype=np.float64,
                            check_symm=False, check_pcon=False, check_herm=True)
    log("Hermiticity check passed. Starting dense diagonalization...")
    E, V = H_sector.eigh()
    wall_diag = time.time() - t0
    log(f"dense eigh done in {wall_diag:.1f}s, D={Ns}")

    # Fig 3: overlap of every eigenstate with |Z2>
    Z2 = sum(1 << i for i in range(0, L, 2))
    full = basis_sector.get_vec(V, sparse=True)
    row = np.asarray(full[Z2, :].todense()).flatten()
    overlap2 = row ** 2
    log(f"Fig 3: computed |<Z2|E_n>|^2 for all {Ns} eigenstates in this sector "
        f"(sum of overlap in this sector = {np.sum(overlap2):.4f}, remainder lives in the k=pi sector)")

    # Fig 4: level statistics -- remove exact zero modes, take central window, unfold locally
    tol = 1e-8
    nonzero_mask = np.abs(E) > tol
    n_zero = np.sum(~nonzero_mask)
    E_nz = np.sort(E[nonzero_mask])
    Dnz = len(E_nz)
    lo, hi = int(0.2 * Dnz), int(0.8 * Dnz)
    E_window = E_nz[lo:hi]
    diffs = np.diff(E_window)
    s_spacing = diffs / np.mean(diffs)
    r_n = np.minimum(diffs[:-1], diffs[1:]) / np.maximum(diffs[:-1], diffs[1:])
    r_mean = float(np.mean(r_n))
    log(f"Fig 4: removed {n_zero} exact zero modes, level-stat window has {len(E_window)} levels, "
        f"mean gap ratio <r>={r_mean:.4f} (Poisson~0.386, GOE/Wigner-Dyson~0.5295)")

    results["fig3"] = {"E": E.tolist(), "overlap2": overlap2.tolist()}
    results["fig4"] = {"s_spacing": s_spacing.tolist(), "r_mean": r_mean, "n_zero_modes": int(n_zero), "D": Ns}
    results["wall_diag"] = wall_diag
    results["Ns_sector"] = Ns
    checkpoint(results)

    # ---------------- Fig 2: quench dynamics in the full constrained space ----------------
    log(f"Building full constrained basis (no symmetry) for L={L}...")
    t0 = time.time()
    basis_full = make_pxp_basis(L)
    Ns_full = basis_full.Ns
    expected = lucas(L)
    assert Ns_full == expected, f"basis dimension {Ns_full} != Lucas({L})={expected}"
    log(f"full constrained dimension Ns_full={Ns_full} matches Lucas({L})={expected} -- OK")

    H_full = hamiltonian([["x", Xflip]], [], basis=basis_full, dtype=np.float64,
                          check_symm=False, check_pcon=False, check_herm=True)

    def make_state(pattern_sites):
        s = sum(1 << i for i in pattern_sites)
        idx = basis_full.index(s)
        v0 = np.zeros(Ns_full, dtype=np.complex128)
        v0[idx] = 1.0
        return v0

    initial_states = {
        "Z2": make_state(range(0, L, 2)),
        "Z3": make_state(range(0, L, 3)),
        "Z4": make_state(range(0, L, 4)),
        "0": make_state([]),
    }

    t_max = 25.0
    n_times = 150          # full resolution for the (cheap) zz correlator
    n_ent_times = 20       # subsampled resolution for the (expensive, SVD-based) entanglement entropy
    times = np.linspace(0.0, t_max, n_times)
    ent_idx = np.unique(np.linspace(0, n_times - 1, n_ent_times).astype(int))

    La = L // 2
    Lb = L - La

    def entanglement(psi):
        a_idx = (states_int & ((1 << La) - 1)).astype(np.int64)
        b_idx = (states_int >> La).astype(np.int64)
        M = np.zeros((1 << La, 1 << Lb), dtype=np.complex128)
        M[a_idx, b_idx] = psi
        sv = np.linalg.svd(M, compute_uv=False)
        p = sv ** 2
        p = p[p > 1e-14]
        return float(-np.sum(p * np.log(p)))

    H_csr = -1j * H_full.tocsr(time=0.0)  # generator for expm_multiply: d/dt psi = -i H psi

    states_int = basis_full.states
    bit0 = (states_int >> 0) & 1
    bit1 = (states_int >> 1) & 1
    z0 = 1.0 - 2.0 * bit0.astype(np.float64)
    z1 = 1.0 - 2.0 * bit1.astype(np.float64)

    dynamics = {}
    for name, v0 in initial_states.items():
        t1 = time.time()
        log(f"Fig 2: evolving from |{name}> quench state "
            f"(batched Krylov expm_multiply, all {n_times} time points in one call)...")
        psi_traj = sp.linalg.expm_multiply(H_csr, v0, start=0.0, stop=t_max, num=n_times, endpoint=True)
        t_evolve = time.time() - t1
        log(f"  |{name}>: trajectory computed in {t_evolve:.1f}s, now computing observables "
            f"({n_times} zz points, {len(ent_idx)} entanglement points)...")
        zz = np.zeros(n_times)
        for j in range(n_times):
            prob = np.abs(psi_traj[j]) ** 2
            zz[j] = np.sum(prob * z0 * z1)
        S_sparse = []
        for k, j in enumerate(ent_idx):
            S_sparse.append(entanglement(psi_traj[j]))
            log(f"  |{name}>: entanglement point {k+1}/{len(ent_idx)} (t-index {j})")
        wall = time.time() - t1
        log(f"Fig 2: |{name}> quench done in {wall:.1f}s (evolve {t_evolve:.1f}s + observables {wall - t_evolve:.1f}s)")
        dynamics[name] = {
            "S_times": times[ent_idx].tolist(), "S": S_sparse,
            "zz": zz.tolist(), "wall": wall,
        }
        results["fig2"] = {"times": times.tolist(), "dynamics": dynamics}
        results["Ns_full"] = Ns_full
        checkpoint(results)

    results["wall_dynamics_total"] = sum(dynamics[k]["wall"] for k in dynamics)
    checkpoint(results)
    log("all figures done, raw_results.json is final")


if __name__ == "__main__":
    main()
