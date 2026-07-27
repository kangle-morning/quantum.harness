# Survey notes — quantum many-body scars

Built by `/survey` on 2026-07-26, following the beginner-training Track 2 ED
reproduction of Turner et al. 2018 (arXiv:1711.03528). Scope: (1) the
mathematical mechanism explaining why scars exist, and (2) proposed
applications exploiting them.

## Field landscape

**The discovery and its immediate follow-up (2017-2019).** Turner et al.
[@turner_2018_quantum] discovered quantum many-body scars in the PXP model
(Rydberg-blockade chain), explaining the anomalous $|Z_2\rangle$ revivals
observed experimentally. Weeks later, the same group's follow-up,
Choi, Turner, Pichler et al. [@choi_2019_emergent], identified the algebraic
origin: an emergent SU(2) spectrum-generating algebra acting within the scar
subspace, and showed a deformed Hamiltonian makes the revivals nearly perfect.

**Unifying algebraic frameworks (2020-2022).** Moudgalya, Regnault, Bernevig
[@moudgalya_2020_etapairing] generalized the older $\eta$-pairing
construction in Hubbard models into a "Restricted Spectrum Generating
Algebra" (RSGA), showing it explains equally-spaced scar towers across many
unrelated-looking models (Hubbard variants, AKLT). In parallel, Omiya and
Müller [@omiya_2022_quantum] showed the PXP model's own scars arise from a
"hidden projector embedding" — a generalization of the original
Shiraishi-Mori (2017) construction — closely related to, but a distinct
lineage from, the SGA framework.

**Structural closure (2026).** Omiya [@omiya_2026_any] proved a general
structural theorem: *any* local Hamiltonian hosting ferromagnetic-type scar
states must admit a generalized Shiraishi-Mori decomposition. This
essentially explains *why* the projector-embedding structure keeps
reappearing across the field's many independently-discovered scar models.

**Applications (2021-2024), mostly metrology and quantum information.**
Desaules, Pietracaprina, Papić, Goold, Pappalardi [@desaules_2021_extensive]
showed the SU(2)-algebra scar states carry extensive multipartite
entanglement (superextensive quantum Fisher information), directly motivating
Dooley, Pappalardi, Goold [@dooley_2022_entanglement], who showed this
entanglement can be harnessed for phase estimation beating the standard
quantum limit. Wang, Yuan, Zhang et al. [@wang_2023_embedding] proposed
embedding scars into decoherence-free subspaces of an open (dissipative)
system, stabilizing them against noise for metrology use. Garcia, Bu, Chen,
Graf [@garcia_2024_resource] took a more information-theoretic angle,
framing scarred revivals as a resource for recovering quantum information
scrambled by chaotic dynamics (Hayden-Preskill-style decoding).

## Key open problems

- Whether the Shiraishi-Mori / projector-embedding picture and the
  spectrum-generating-algebra picture are two views of one underlying
  structure, or genuinely distinct mechanisms that happen to coincide on
  known examples — [@omiya_2026_any]'s 2026 structural theorem narrows this
  for the ferromagnetic-tower case specifically, but the general question for
  non-ferromagnetic-type scars (like the PXP model's own scars) is less settled.
- How to engineer stronger, more robust scarred entanglement resources
  (larger QFI density, longer coherence under realistic noise) for practical
  metrology, beyond the proof-of-principle protocols in
  [@dooley_2022_entanglement] and [@wang_2023_embedding].
- **Does scarring survive away from the fine-tuned Δ=0 point, and if so, how
  would you even detect it?** (Flagged 2026-07-27, during Track 5 challenge
  ideation, not yet surveyed.) The PXP Hamiltonian carries a detuning term
  $-\Delta\sum_i n_i$ that our reproduction fixed at $\Delta=0$ throughout.
  Moving $\Delta$ away from 0 drives a *separate*, better-understood physical
  effect — a ground-state Ising-type transition from a disordered to a
  Z₂-ordered phase — but whether the *scarring* itself (a dynamical/spectral
  phenomenon, distinct from the ground-state transition) persists, weakens,
  or vanishes as Δ moves is a genuinely open question here. The sharp reason
  this is hard, not just untried: $|Z_2\rangle$ works as the revival witness
  at Δ=0 specifically because of the fine-tuned SU(2) algebra identified in
  [@choi_2019_emergent] — away from that point there is no guarantee
  $|Z_2\rangle$ (or any simple product state) is still the right witness, so
  a naive quench-and-look-for-revival approach (the method used for Fig. 2 of
  the reproduction) may not even find scarring if it's there. Detecting it
  would likely require falling back to the eigenstate-outlier search used for
  Fig. 3 (scan the full spectrum for anomalous states) rather than picking a
  witness state in advance — a materially harder, more open-ended
  investigation than a simple parameter sweep.

## Key bottlenecks

- Scar states are a vanishing fraction of the full Hilbert space as system
  size grows — any application that relies on preparing or addressing them
  specifically faces a shrinking target as you scale up, in tension with the
  larger-scale entanglement resources many applications want.
- Real experimental platforms (Rydberg arrays, trapped ions, superconducting
  qubits) always have some residual noise/dissipation; several application
  proposals ([@wang_2023_embedding]) are explicitly a response to this —
  using dissipation engineering to protect scars rather than fighting it —
  but this adds engineering complexity on top of the already-delicate scar
  construction itself.
