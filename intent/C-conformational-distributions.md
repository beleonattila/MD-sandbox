# Intent: branch C — conformational distributions

- **Author:** Attila Beleon
- **Status:** draft — **build this branch first**
- **Created:** 2026-09-27
- **Ladder:** `docs/LADDER.md` · **Systems:** `docs/SYSTEMS.md`

## Problem

Function is a property of an ensemble, not of a structure. A crystal structure or
an AlphaFold prediction is approximately the mode of a distribution; the states at
5%, 1% and 0.1% occupancy are invisible in that representation and are frequently
the ones that matter — for catalysis, for binding by conformational selection, for
substrate access. Any method that reasons over a single structure is blind to this
by construction. This branch makes the distribution the object being computed.

## What this branch does

Computes free energy surfaces and state populations, and compares them to published
surfaces and to ensemble-averaged experimental observables.

Alanine dipeptide first, as a correctness check — the Ramachandran FES is known, it
takes minutes, and if it comes out wrong nothing above it can be trusted. Then
metadynamics and umbrella sampling on the ADK domain coordinate. Then an MSM over
the ADK trajectory set, sharing trajectories with branch B.

## Why this branch is first

It has no bio-safety surface, the lowest compute cost of the four, and it exercises
the machinery — PLUMED, collective variables, convergence diagnostics, the results
schema — that every other branch depends on. It is also the branch closest to the
argument in `Ensemble_Problem_Briefing`, and the one whose output is most legible to
someone who works on enzyme function.

## Out of scope

- Claiming a converged FES without a convergence diagnostic. Block analysis or
  time-resolved reconstruction, every time.
- Kinetics from an MSM without implied-timescale validation and a Chapman-Kolmogorov
  test.
- Dynamics-versus-electrostatics arguments about catalysis. This branch computes
  populations; interpreting them mechanistically is branch D's problem, and it is
  contested territory — see the note there.

## Done when

1. The alanine dipeptide FES matches published surfaces within the stated tolerance.
2. An ADK domain-coordinate FES exists from both metadynamics and umbrella sampling,
   and the two agree within their error bars — or the disagreement is explained.
3. An MSM with validated implied timescales gives state populations, compared to
   experimental distributions where they exist.
4. Every FES ships with its convergence diagnostic in the same figure.

**Error bars (decided 2026-12-29):** statistical only, one force field; at L0/L1 only the
sensitivity to starting structures. See `docs/GROUND_TRUTH.md`, Metrics.

**ala2 against experiment (2026-12-29).** Unbiased MD, metadynamics and the MSM agree on an
αR population of 0.30–0.31 (± 0.02–0.03). Vibrational spectroscopy gives 0.11, and 0.04–0.18
over all sources (`data/experimental/ala2_populations.yml`). The methods agree and are all
outside that range, so the gap is the force field, not the sampling. L0 and L1 give 0.33 and
0.38. The first umbrella row (0.11 ± 0.09) matches only because it is not converged.

**Two flawed L3 rows (2026-12-29).** ψ did not mix inside the φ-only umbrella windows (at
φ = −54°, αR occupancy 0.64 in the first half and 0.00 in the second), so
`umbrella_mbar_phi_psi` biases both angles from two starting structures. The first MSM error
(0.009) was 2.6× below the replicate scatter; `msm_deeptime_trajboot` resamples whole
replicates and gives 0.310 ± 0.023. The old rows stay in `results/` as superseded.

**The two-angle umbrella is not converged either (2026-12-29).** At 100 ps per window it gives
αR 0.294 ± 0.054, which agrees with MD, metadynamics and the MSM — and fails all three
acceptance checks written into its config before it ran: the two starting structures differ by
0.073 in basin population and the halves by 0.074 (limit 0.05), and the weakest overlap link
across the grid is 0.0023 (limit 0.015). Agreement with the other methods is not evidence of
convergence, so the row is marked `not_converged` in `src/mdbench/branch_c/score.py` and
`c_scores.csv`. `umbrella_mbar_phi_psi_long` (500 ps per window) was the retry, and it failed too, in a way
that rules out the obvious explanation. Five times the sampling fixed the halves check
(0.074 -> 0.019) and made the starts **far worse** (0.073 -> 0.355: αR 0.149 from C7eq against
0.503 from αR), with the weakest overlap link falling to 0.0003. So the windows are not short,
they are weakly coupled: k = 50 kJ/mol/rad² gives a window width of 12.8° against 24° spacing,
and on a 2D grid that leaves MBAR almost nothing to connect windows through, so each start
solves a differently-connected problem. Within a window the molecule was not trapped — 94 of
225 windows changed basin label at least once. `umbrella_mbar_phi_psi_soft` (k = 12.5) tested that
reading **and refuted it**: the weakest overlap link did not improve (0.0002), and the starts
still differed by 0.305. Softer windows were the wrong fix.

**The cause: a few windows stuck on either side of a φ barrier (2026-12-29).** Comparing the
same window between the two starts, 219 of 225 agree at k = 50 (500 ps). The other 6 are centred
on φ = 0° or 120°, and each start sampled a different region there: at (0°, 0°) one run sat at
φ = +43° and the other at −46°. At k = 12.5 there are 25 such windows. The halves check cannot
see this, because a stuck window agrees with itself.

Re-solving the stored k = 50 data (every 5th frame) without those 6 windows:

| Windows used | αR from C7eq | αR from αR | Difference | Weakest link |
|---|---|---|---|---|
| all 225 | 0.164 | 0.494 | 0.330 | 0.0008 |
| 219 (total variation between starts ≤ 0.5) | 0.355 | 0.330 | 0.025 | 0.0045 |

Pooled αR is 0.343 either way. This was chosen after seeing the failure and still misses the
overlap limit (0.015), so it explains the failure but is not a converged result and adds no row.

An earlier version of this section blamed windows sitting away from their centres and put a
converged grid at 62 h of MD, two orders of magnitude above metadynamics. Both were wrong: MBAR
uses the angles actually sampled, so an offset is not an error. The cost of a converged umbrella
is unknown. A likely fix is extra or stiffer windows near φ = 0° and 120°, each started from its
neighbour. All three runs keep their rows, marked `not_converged`.

## Open questions

- How much simulation does the ADK FES actually need before it stops moving? This is
  the number that determines whether the rest of the repo is feasible on this hardware.
- Do metadynamics and umbrella sampling agree here? When they do not, which is wrong
  is usually a CV-choice problem rather than a sampling problem.
