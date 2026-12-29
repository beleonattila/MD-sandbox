# Intent: branch D — enzymatic properties

- **Author:** Attila Beleon
- **Status:** in progress — KSI L0/L1 run and staged (`src/mdbench/branch_d/`, `configs/d_*.yml`); L2 configured, not run; chorismate mutase surveyed but not built
- **Created:** 2026-09-27
- **Ladder:** `docs/LADDER.md` · **Systems:** `docs/SYSTEMS.md`

## Problem

"Which enzyme is faster, and why" is the question enzyme engineering actually asks,
and it is the least solved of the four. Ranking variants by kcat from structure is
not a solved problem and nothing in this repo will solve it. What *is* achievable is
reproducing published quantitative structure–activity relationships, and thereby
learning exactly which part of the problem the computation can and cannot reach.

## What this branch does

Reproduces two measured relationships rather than predicting new ones:

- **Ketosteroid isomerase** — active-site electric field against kcat across a mutant
  series, where a linear free-energy relationship has been measured. This is
  electrostatic preorganisation made directly computable, and it is the most
  tractable honest result available here.
- **Chorismate mutase** — a unimolecular pericyclic reaction with no covalent
  chemistry, the textbook QM/MM barrier, with published distal-mutation data.

L4 for this branch is one GFN2-xTB QM/MM profile. That is the ceiling on this
hardware and it is enough.

## Out of scope

- Predicting kcat for uncharacterised enzymes. Not achievable; claiming otherwise
  would be the most dishonest thing this repo could do.
- TEM-1 acylation work beyond reproducing published variant effects — see the scope
  limit in `docs/SYSTEMS.md`.
- Reactive ML potentials. Frontier work, not turnkey, and including them in v1
  guarantees v1 never ships.
- DFT-level QM/MM free energies. Single-point corrections only.

## Done when

1. The KSI field-versus-kcat relationship is reproduced, with the computed fields
   correlated against the published measurements and the correlation reported with
   a confidence interval.
2. A chorismate mutase PMF exists at L3 (classical) and L4 (xTB QM/MM), with the
   barrier compared to experiment and the gap explained rather than excused.
3. Where the distal-mutation effects are not reproduced, that is written up as a
   result — with which of the four ensemble mechanisms could account for it, and
   which the method used is structurally unable to see.

## Progress (2026-12-29)

Ketosteroid isomerase. The scored observable is the ensemble-average electric field the
active site exerts on the C=O bond of bound 19-nortestosterone, which vibrational Stark
effect spectroscopy measures directly (`data/experimental/ksi_field_vs_barrier.yml`,
doi:10.1126/science.1259802). Systems are built from 5KP4 (pKSI + 19-NT, 1.71 A) with
Sage 2.3.0 + ff14SB, TIP3P, 0.05 M NaCl — the same builder branch A uses. Magnitudes are
compared, not signed values: which direction a paper projects onto is rarely stated, and
the signed value is kept as a diagnostic.

| Variant | L0 null (bulk water) | L1 static crystal field | Measured |
|---|---|---|---|
| WT | 40 ± 10 | 70.6 ± 9.4 | 144 ± 6 |
| Y16F | 40 ± 10 | 46.2 ± 9.6 | 60 ± 3 |
| Tyr16 H-bond contribution | 0 | 24.4 | 84 ± 7 |
| cost | seconds, no structure | seconds per variant | — |

- **Fixed point charges underestimate the field by about half** on the wild type
  (70.6 against 144), and underestimate the Tyr16 hydrogen-bond contribution by a factor
  of about 3.5 (24.4 against 84). This reproduces a negative result the source reports itself
  (its text S4 and fig. S8: fields from classical MD of this complex do not agree with
  its measurements), so L1 and L2 here are a reproduction, not an open question.
- **The null is beaten, but only just, and only on the wild type.** L1 moves 31 MV/cm
  towards the measurement on WT and 6 MV/cm on Y16F, leaving a gap of 73 and 14.
- **Uncertainties are truncation-only.** The L1 error bar is half the spread of the
  Coulomb sum across cutoffs of 12-16 A. It does not cover the much larger errors: one
  configuration with unequilibrated packmol water, fixed charges with no polarisation,
  and the missing dimer partner (below). Do not read it as an accuracy estimate.
- **Two limitations are recorded, not excused.** Only the ligand-bearing subunit is
  prepared, although the biological unit is a dimer and the source attributes about half
  the field to the protein beyond the two active-site hydrogen bonds; and the mutant is
  built by rebuilding a side chain on the wild-type backbone, not from its own structure.
  Both are in `systems/ksi/prep.yml` under `decisions`.
- **Two periodic-box errors, both fixed.** The prepared boxes are rhombic dodecahedra. Treating
  one as orthorhombic gave 5331 MV/cm. Switching periodicity off instead looked fine but missed
  54 charges stored in neighbouring cells, and gave 66.9 (WT) and 47.0 (Y16F). Every charge is
  now taken at its nearest triclinic image, checked against a brute-force sum over neighbouring
  cells. The old rows (`static_crystal_field`) stay in `results/` and are not scored; the
  current ones are `static_crystal_field_pbc`.
- **The sum has not converged with cutoff.** WT gives 58.6, 77.3, 60.0 and 70.6 MV/cm at 12, 14,
  15 and 16 A, because a sharp cutoff splits charged groups. The error bar covers that spread.
- **Only two variants have verified references.** The published correlation spans Y16S,
  D103N, D103L, Y57F and D40N, whose frequencies and barriers are in the source's table S2
  — supplementary material that was not retrieved. Until it is, the field-versus-barrier
  line (`dG = 1.05|F| + 18.8`, R^2 = 0.98) cannot be scored, only quoted. D40N is excluded
  from that line in the source itself: it kills the rate ~10^6-fold while shifting the
  frequency by 6 cm^-1, because Asp40 is the general base rather than an electrostatic
  stabiliser.
- **Not done:** L2 (short MD, 3 replicates per variant, `configs/d_ksi_l2_md.yml`) is
  configured and needs a GPU; L3 and L4 are not designed for KSI.

Chorismate mutase. Surveyed, not built (`systems/cm/prep.yml`,
`python -m mdbench.branch_d.cm_prep`). 2CHT holds four trimers with a transition-state
analogue (TSA) in all twelve sites; 1DBF is one trimer at 1.30 A with no ligand. Arg7 and
Arg90 are resolved in every chain surveyed.

- **Blocked on a multi-chain preparation.** Every one of the twelve TSA sites in 2CHT is
  lined by two chains, confirming from the coordinates that the active site is
  interfacial. The repo's protein preparation keeps a single chain, so no chorismate
  mutase level can run until that is extended. This is the next piece of work on this
  branch and it is not started.
- **The reaction coordinate is undesigned.** The Claisen rearrangement makes and breaks
  bonds, so a fixed-charge force field cannot follow it: an L3 "classical PMF" needs a
  reactive treatment or it is not a reaction path. Barriers to compare against are in
  `data/experimental/cm_activation_parameters.yml` (uncatalysed 24.5, BsCM 15.4 kcal/mol),
  but every one of those numbers was read in a third paper's table rather than in the
  primary experimental papers, and is marked `secondary_source: true` until that is fixed.

## Open questions and one live wire

- Does the classical force field get the KSI field right at all? It has no explicit
  polarisation, and this is precisely where that should hurt.
- **The dynamics-versus-electrostatics argument is contested.** Warshel has argued
  at length that dynamical contributions to catalysis are routinely overclaimed and
  that electrostatic preorganisation does the work. Write results in terms of
  populations and electrostatics; do not assert a dynamical explanation the data
  does not force. Stating "it appears to act through the ensemble — populations and
  electrostatics rather than contacts" is defensible; "it is a dynamics effect" is
  a claim this repo cannot support.
- Ranking distal mutations needs ΔΔG‡ to roughly 1 kcal/mol. That is at or past the
  state of the art. Expect L3 and L4 to both fail at it, and report the failure.
