"""Build the comparison figure: ED (idealized PXP) vs QCS (finite-V circuit)."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNDIR = os.path.join(os.path.dirname(__file__), "..", "results", "20260727-090513-challenge-pxp-scars")
RUNDIR = os.path.abspath(RUNDIR)

with open(os.path.join(RUNDIR, "qcs_results.json")) as f:
    d = json.load(f)

os.makedirs(os.path.join(RUNDIR, "figs"), exist_ok=True)

times = np.array(d["times"])
zz = np.array(d["zz"])
S_t = np.array(d["S_sparse_times"])
S = np.array(d["S_sparse"])

ed_times = np.array(d["ed_comparison_times"])
ed_zz = np.array(d["ed_comparison_zz"])
ed_S_t = np.array(d["ed_comparison_S_times"])
ed_S = np.array(d["ed_comparison_S"])

fig, axes = plt.subplots(2, 1, figsize=(6, 5.5), sharex=True)

axes[0].plot(ed_S_t, ed_S, "o-", color="tab:blue", label=f"ED (ideal, V=inf constraint)", markersize=4)
axes[0].plot(S_t, S, "s--", color="tab:red", label=f"QCS circuit (V={d['V']:.0f})", markersize=4)
axes[0].set_ylabel(r"$S$ (entanglement entropy)")
axes[0].legend(frameon=False, fontsize=9)
axes[0].set_title(r"$|Z_2\rangle$ quench: ED (idealized PXP) vs QCS (finite blockade)")

axes[1].plot(ed_times, ed_zz, "-", color="tab:blue", lw=1.3, label="ED (ideal)")
axes[1].plot(times, zz, "--", color="tab:red", lw=1.0, label=f"QCS (V={d['V']:.0f})")
axes[1].set_ylabel(r"$\langle Z_i Z_{i+1}\rangle$")
axes[1].set_xlabel(r"$t$")
axes[1].set_xlim(0, times[-1])
axes[1].legend(frameon=False, fontsize=9)

for ax in axes:
    ax.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(RUNDIR, "figs", "qcs_crosscheck.png"), dpi=150)
plt.close()
print("wrote qcs_crosscheck.png")
