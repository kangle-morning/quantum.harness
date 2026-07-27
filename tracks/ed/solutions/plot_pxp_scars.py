"""Build Fig 2, 3, 4 plots from raw_results.json, matching the paper's layout."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNDIR = os.path.join(os.path.dirname(__file__), "..", "results", "20260726-102450-turner2018-scars")
RUNDIR = os.path.abspath(RUNDIR)

with open(os.path.join(RUNDIR, "raw_results.json")) as f:
    d = json.load(f)

os.makedirs(os.path.join(RUNDIR, "figs"), exist_ok=True)

# ---------------- Fig 2 ----------------
fig, axes = plt.subplots(2, 1, figsize=(5.5, 5.5), sharex=True)
colors = {"0": "tab:orange", "Z2": "tab:blue", "Z3": "tab:green", "Z4": "tab:red"}
labels = {"0": r"$|0\rangle$", "Z2": r"$|Z_2\rangle$", "Z3": r"$|Z_3\rangle$", "Z4": r"$|Z_4\rangle$"}

times = np.array(d["fig2"]["times"])
for name in ["0", "Z2", "Z3", "Z4"]:
    dyn = d["fig2"]["dynamics"][name]
    S_t = np.array(dyn["S_times"])
    S = np.array(dyn["S"])
    axes[0].plot(S_t, S, "o-", color=colors[name], label=labels[name], markersize=4)
axes[0].set_ylabel(r"$S$")
axes[0].legend(frameon=False, fontsize=9)

for name in ["Z2", "Z3", "Z4", "0"]:
    dyn = d["fig2"]["dynamics"][name]
    zz = np.array(dyn["zz"])
    axes[1].plot(times, zz, "-", color=colors[name], lw=1.3 if name == "Z2" else 1.0)
axes[1].set_ylabel(r"$\langle Z_i Z_{i+1}\rangle$")
axes[1].set_xlabel(r"$t$")
axes[1].set_xlim(0, times[-1])
for ax in axes:
    ax.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(RUNDIR, "figs", "fig2.png"), dpi=150)
plt.close()

# ---------------- Fig 3 ----------------
E = np.array(d["fig3"]["E"])
overlap2 = np.array(d["fig3"]["overlap2"])
mask = overlap2 > 1e-16
plt.figure(figsize=(5.5, 4))
plt.scatter(E[mask], np.log(overlap2[mask]), s=10, alpha=0.6, color="tab:purple")
plt.xlabel(r"$E$")
plt.ylabel(r"$\log|\langle Z_2|\psi\rangle|^2$")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(RUNDIR, "figs", "fig3.png"), dpi=150)
plt.close()

# ---------------- Fig 4 ----------------
s = np.array(d["fig4"]["s_spacing"])
r_mean = d["fig4"]["r_mean"]

x = np.linspace(0.001, 5, 400)
P_poisson = np.exp(-x)
# Wigner-Dyson (GOE) surmise
P_wd = (np.pi / 2) * x * np.exp(-np.pi * x**2 / 4)
# Semi-Poisson
P_sp = 4 * x * np.exp(-2 * x)

plt.figure(figsize=(5.5, 4))
plt.hist(s, bins=30, range=(0, 5), density=True, alpha=0.5, color="tab:gray", label=f"L=24 data ($\\langle r\\rangle$={r_mean:.3f})")
plt.plot(x, P_poisson, "b--", label="Poisson (P)")
plt.plot(x, P_sp, "g-", label="Semi-Poisson (SP)")
plt.plot(x, P_wd, "k--", label="Wigner-Dyson (WD)")
plt.xlabel(r"$s$")
plt.ylabel(r"$P(s)$")
plt.xlim(0, 5)
plt.legend(frameon=False, fontsize=9)
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(RUNDIR, "figs", "fig4.png"), dpi=150)
plt.close()

print("wrote fig2.png, fig3.png, fig4.png")
