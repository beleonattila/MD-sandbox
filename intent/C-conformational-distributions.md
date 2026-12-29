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

**The actual cause, measured (2026-12-29).** The restraint was never strong enough to hold a
window where the grid says it should be. Per window, the fraction of time spent within one grid
spacing (24°) of its own assigned centre:

| k (kJ/mol/rad²) | median time at its centre | windows there under half the time | mean &#124;sampled − centre&#124; |
|---|---|---|---|
| 50 | 0.48 | 51% | 22.7° |
| 12.5 | 0.04 | 93% | 47.2° |

Balancing the restoring force against that displacement puts the free-energy slope at a median
22 and a p90 of 40 kJ/mol/rad, against which k = 50 gives way. So the windows slide into whichever
minimum is nearest, the barrier regions are never sampled at the positions MBAR is told they
were, and the answer keeps a memory of the single structure each start was launched from — which
the runner drags across the whole plane in 50 ps of equilibration. Softening k only freed the
windows further. This also explains the pattern that misled me: more sampling per window settles
each window more firmly into its own displaced basin, so the halves check improves while the
start-to-start disagreement grows.

**What a converged 2D grid would cost here.** Pinning a window within 8° against a 54 kJ/mol/rad
slope needs k ≈ 390, whose thermal width is 4.6°; keeping neighbours overlapping then needs about
61 windows per axis, 3721 per start, roughly **62 h of MD** at the 60 ns/h measured for this box,
plus an MBAR solve over ~7400 states. Well-tempered metadynamics and the MSM each converge on the
same observable in about **0.5 h**.

**Stopped here, after three attempts.** The ladder's job is to find where extra rigour stops
paying, and this is a clean instance: on a 2-D surface with barriers of this height, a grid
umbrella costs roughly two orders of magnitude more GPU time than an adaptive method for the same
number, and a grid cheap enough to run does not impose its own grid. All three runs keep their
rows, marked `not_converged` with the check each failed. A correct implementation would also seed
each window from its neighbour rather than from one structure per start; that is recorded here
rather than attempted.

## Open questions

- How much simulation does the ADK FES actually need before it stops moving? This is
  the number that determines whether the rest of the repo is feasible on this hardware.
- Do metadynamics and umbrella sampling agree here? When they do not, which is wrong
  is usually a CV-choice problem rather than a sampling problem.
