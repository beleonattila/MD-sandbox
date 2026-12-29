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

| Variant | L0 null (bulk water) | L1, monomer | L1, A+B dimer | Measured |
|---|---|---|---|---|
| WT | 40 ± 10 | 12.2 ± 2.5 | 10.7 ± 0.8 | 144 ± 6 |
| Y16F | 40 ± 10 | 48.4 ± 0.7 | 49.2 ± 0.5 | 60 ± 3 |
| cost | seconds, no structure | ~7 min | ~19 min | — |

- **L1 is worse than the null on the wild type.** The null predicts bulk water's 40 MV/cm for
  every variant and is 104 MV/cm from the measurement; L1 is 134 MV/cm away. L1 beats the null
  on Y16F (error 10 against 20) and not on WT, so on this observable the first rung of the
  ladder does not pay. The source says the same of classical MD of this complex (its text S4
  and fig. S8), so this is a reproduction, not a surprise.
- **The computed ranking is inverted.** Experiment puts the wild type far above Y16F (144
  against 60) because Tyr16 donates a hydrogen bond to the probe carbonyl. Fixed point charges
  on one structure put the wild type *below* Y16F (10 against 50): the hydroxyl oxygen's lone
  pairs and its proton nearly cancel at the bond midpoint, and nothing in a static structure
  recovers the measured enhancement.
- **What actually produced the earlier numbers was one hydrogen (2026-12-29).** L1 was first
  reported as 66.9, then 70.6 after the periodic-image fix. Both came from a Tyr16 hydroxyl
  left 57 kJ/mol above its own minimum, pointing away from the ligand. The cause is in the
  preparation: the protein is protonated *before* the ligand is placed, so OpenMM orients the
  hydrogen network in an empty pocket, and it does so from random starting offsets drawn from
  Python's global `random`, unseeded. Two identical preparations of the same structure differed
  by 85 MV/cm in the wild-type field, with opposite signs, against a quoted uncertainty of ±9.
  A torsion scan of the Tyr16 hydroxyl is unambiguous: the minimum is at 135-150° from where
  the preparation left it, and the field there is -5.8 to -14.3 MV/cm, not +70.
  - `prep.hydrogen_seed` now makes placement reproducible (verified identical over repeats).
  - `orient_polar_hydrogens` scans every -OH/-SH within 8 A of the ligand in the assembled
    complex and takes the lowest-energy angle; `relax_hydrogens` then minimises the hydrogens
    with the heavy atoms restrained. Only the `..._horient` methods do this, and only their rows
    are scored. The ligand's own 17-hydroxyl was mis-oriented too, by 26 kJ/mol.
  - Two preparations that disagreed by 85 MV/cm with opposite signs now agree inside their
    uncertainties: 10.3 ± 10.7 against 17.4 ± 7.6 on the wild type, 50.2 against 50.0 on Y16F.
    That agreement, between structures built independently, is the check that the protocol is
    defined at all. In the dimer Tyr16 was already at its minimum and was not turned.
- **The missing dimer partner costs 0.4 MV/cm, not "about half the field".** `prep.yml` recorded
  the single-subunit preparation as a bias of unknown size. Decomposing the field settles it:
  the partner subunit contributes +0.4 MV/cm, the rest of the protein outside residue 16 a
  steady +53, and residue 16 everything else. The dimer is now built anyway
  (`configs/d_ksi_prep_dimer.yml`, chains A+B of REMARK 350), because an interfacial site should
  not be guessed at, but it was not the error.
- **The error bars were measuring a numerical artifact, and no longer are (2026-12-29).** L1
  summed the lattice to a cutoff and took the spread across cutoff radii as the uncertainty.
  Both halves of that were wrong. Truncating per *atom* slices through charged groups: the
  sphere carries -5.7 e of spurious net charge at 14 A, and the wild-type field jumped 19 MV/cm
  between 12 and 16 A. Summing whole residues instead removes that jitter (spread 18.7 -> 2.1
  MV/cm over 10-16 A), and an Ewald sum removes the cutoff altogether.
  - `efield.ewald_field` sums the whole periodic lattice. It agrees with a direct lattice sum
    to 1e-6 in a cubic box and 3e-7 in a triclinic one, and is independent of its own splitting
    parameters to 0.01 MV/cm. The probe's own charges leave by subtracting their Ewald field,
    not by masking, because the reciprocal part is one sum over the cell.
  - The converged field is 69.7 MV/cm for the wild type **on the as-prepared geometry**, which
    matches the whole-residue plateau at 10-16 A, *not* the 86.8 MV/cm that the atom-based sum
    reached at 24 A. The apparent climb beyond 16 A was itself an artifact of a growing,
    uncompensated sphere - there is no missing long-range contribution.
  - With no truncation left, the uncertainty now comes from re-drawing the hydrogen placement
    five times and re-orienting and re-minimising each (`jitter_hydrogens`), which is what L1
    genuinely cannot determine. The wild type's spread is 2.5 MV/cm and Y16F's 0.7, and that
    ordering is the point: only the wild type has the Tyr16 hydroxyl whose angle is in question.
    In the dimer, where that hydroxyl is held by its hydrogen bond, the spread falls to 0.8.
  - Still **not** covered: polarisation, a single configuration, the rebuilt mutant side chain.
    Those are what L2 exists to test, and L2 needs a GPU.
- **Only two variants have verified references.** The published correlation spans Y16S, D103N,
  D103L, Y57F and D40N, whose values are in the source's table S2 - supplementary material that
  was not retrieved (Europe PMC returned HTTP 500). Until it is, the field-versus-barrier line
  (`dG = 1.05|F| + 18.8`, R^2 = 0.98) cannot be scored, only quoted. D40N is excluded from that
  line in the source itself: it kills the rate ~10^6-fold while shifting the frequency by
  6 cm^-1, because Asp40 is the general base rather than an electrostatic stabiliser.
- **Not done:** L2 (short MD, 3 replicates per variant, `configs/d_ksi_l2_md.yml`) is configured
  and needs a GPU. It is the level that should matter here: a thermal average over hydrogen-bond
  geometries is exactly what a single structure cannot give. L3 and L4 are not designed for KSI.

Chorismate mutase. **Built, and still unscoreable.** The blocker was structural: the BsCM active
site is interfacial, and `prepare_protein` kept one chain. That is fixed, and the A/B/C trimer of
2CHT with the transition-state analogue in the A/C site is prepared and parameterised
(`configs/d_cm_build.yml`, record `systems/cm/build.yml`): 32,711 atoms, 9,002 waters, neutral, the
ligand built as the dianion rather than the deposited neutral diacid. Thirteen residues from **both**
chains lie within 4 A of it - Arg7 and Arg90 from chain A, Lys60 and Arg63 from chain C - which is the
check that the right trimer and the right site were kept, and the builder now refuses a site lined by
one chain. What this does **not** do is produce a row. TSA is a transition-state analogue, not the
substrate, and the Claisen rearrangement makes and breaks bonds, so no classical level can follow the
reaction: the reaction coordinate is still the unresolved design question, and it is a design question
rather than a compute one. The structure is the prerequisite for whatever is chosen, because the TSA
pose is where chorismate gets built. (The survey also found 1DBF: one trimer at 1.30 A but with no
ligand, so 2CHT's 2.20 A was preferred for the complex. Arg7 and Arg90 are resolved in every chain
surveyed.)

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
