# Intent: branch E — hydration free energy

- **Author:** Attila Beleon
- **Status:** L0 and L1 run and scored, 2026-12-30; L2 and L3 configured in spirit, not built
- **Created:** 2026-12-30
- **Ladder:** `docs/LADDER.md` · **Systems:** `docs/SYSTEMS.md`

## Problem

Branches A, C and D all ran into the same wall from different directions. Branch A overbinds
CB7 guests. Branch C's methods agree with each other on an alphaR population of 0.30 and
disagree with every measurement, which puts the blame on ff14SB rather than on sampling.
Branch D's fixed point charges get the KSI field wrong by an order of magnitude even after the
numerics were fixed. In all three the suspect is the force field, but none of them can prove
it, because in each case sampling error and force-field error are tangled together.

Hydration free energy untangles them. It is the free energy of moving one neutral molecule
from vacuum into water, it depends on exactly the nonbonded parameters that set binding
affinities and solvation structure, and the solute is small enough that convergence is not
seriously in doubt. If the force field is good here and bad there, the problem is the protein
or the sampling. If it is bad here too, the other three branches inherit that.

## What this branch does

Scores the hydration free energy of 16 neutral organic molecules drawn from FreeSolv
(642 compounds, CC-BY 4.0, `data/experimental/freesolv/`), at every level of the ladder. The
subset is chosen by a rule recorded in `data/experimental/hydration_free_energy.yml` — neutral,
4–16 heavy atoms, experimental uncertainty ≤ 0.3 kcal/mol, then sampled at evenly spaced ranks
of the measured value so the set spans the range. The rule is blind to how any method scored.

The 16 span **+3.43 kcal/mol** (octafluorocyclobutane, which water pushes out) to **−25.47**
(glucose, which water holds tightly) — a 29 kcal/mol range, far wider than branch A's.

## Hypotheses

1. **The ladder will behave here, unlike elsewhere.** Hydration is the observable force fields
   are most directly fitted to, so each rung should beat the one below it.
   *Status: supported at the first step.* L1 halves the null's error (see below).
2. **The force field, not sampling, limits branches A, C and D.** If L3 here lands inside
   ~1 kcal/mol while branch A's L3 does not, the difference is the protein and the sampling,
   not the parameters. *Status: untestable until L3 runs.*
3. **Polar, flexible solutes are where implicit solvent fails.** *Status: supported.* The worst
   L1 compound by far is glucose, whose hydration depends on a hydrogen-bond network and on
   which way five hydroxyls point — the same thing that moved the KSI field by 85 MV/cm in
   branch D. One conformer cannot see it.

## Progress

| Level | Method | n | MUE (95% CI) | RMSE | Spearman | pairwise | Cost |
|---|---|---|---|---|---|---|---|
| L0 | heavy-atom count, leave-one-out | 16 | **3.99** (1.91–6.61) | 6.43 | 0.24 | 0.58 | &lt;1 s |
| L1 | OBC2 implicit solvent, one conformer | 16 | **2.15** (1.14–3.50) | 3.28 | **0.95** | **0.92** | 11 s |
| L2 | OBC2 averaged over short MD | — | — | — | — | — | not built |
| L3 | alchemical decoupling + MBAR | — | — | — | — | — | not built |

- **L1 beats the null, and it is the first level in the project that clearly does.** The
  decisive number is not the error but the *ranking*: Spearman goes from 0.24 to 0.95 and
  pairwise accuracy from 0.58 — a coin flip — to 0.92. Heavy-atom count cannot order these
  molecules at all; implicit solvent orders them almost perfectly. Set against branch A, where
  docking (MUE 4.35) lost to atom-counting (2.81), and branch D, where L1 loses to the null,
  this is what a working ladder rung looks like.
- **Be careful with the error reduction on its own.** MUE falls from 3.99 to 2.15, but at
  n = 16 the bootstrap intervals overlap (1.91–6.61 against 1.14–3.50), so the error
  improvement alone is not significant. The rank statistics are what carry the conclusion, and
  widening the set is the way to settle the error. Reporting only the MUE drop here would
  overstate what 16 compounds can support.
- **One compound dominates both levels.** Glucose is off by 20.5 at L0 and 10.5 at L1. Dropping
  it gives 2.89 and 1.59 — L1 still wins by the same factor. The compound is kept: the
  selection rule picked it as the extreme of the range, and dropping a hard case because it is
  hard is exactly the curation this project forbids.
- **L1's error bar is not earned.** Every L1 row carries ±1.5 kcal/mol, the documented accuracy
  of OBC2 for neutral organics, because a single-conformer calculation produces no statistics
  of its own. That is stated on the row and in the config, and it is the same mistake branch D
  made in the other direction — there the error bar was computed from a numerical artefact and
  looked rigorous. A declared model uncertainty is honest; a computed-looking one is not.

## Done when

1. L0 and L1 scored on the subset. **Met 2026-12-30.**
2. L3 (alchemical decoupling, MBAR) run on the same 16 compounds, with a convergence check per
   compound, and scored. Each compound is a small solute in a small box, so this is the
   cheapest L3 in the project — hours, not days, and it needs the GPU.
3. A statement, with numbers, of whether the force field's hydration error is big enough to
   account for branch A's binding error. That is the whole reason this branch exists.

## Open questions

- **Does L2 even make sense here?** Averaging an implicit-solvent term over explicit-solvent MD
  mixes two solvent models. Branch A does it at L2 and it is the worst-scoring level in the
  project (MUE 28 kcal/mol). The honest L2 for this branch may be an *explicit*-solvent average
  with no GB term at all, or L2 may deserve to be skipped and labelled as skipped.
- **Should charged solutes be included?** FreeSolv has them, and net-charge corrections are
  exactly what branch A's ABFE already handles with co-alchemical counterions. Including them
  would test that machinery against measurements instead of against itself.
- **Is 16 compounds enough?** It is enough to see a factor-of-two difference between rungs. It
  is not enough to compare force fields. Widening the set costs nothing at L0 and L1 and
  scales linearly at L3.
