# Decision log

Decisions already made are listed first, then the questions still open. Development
paused on 2026-10-18 for the user to study the results and do background research.
None of the open questions may be acted on until the user answers it.

## Made

| date | branch | decision | why |
|---|---|---|---|
| 2026-10-17 | A | CB7 first, then T4L L99A. Sage 2.3.0 (NAGL) + ff14SB, TIP3P, 0.05 M NaCl. Each system is parameterised once and reused by every level. | Debug the alchemical machinery on a system that finishes in hours, and keep the parameters fixed across the ladder. |
| 2026-10-17 | A | L0 null is the heavy-atom count, leave-one-out. L1 is Vina rigid-ensemble docking. L2 is single-trajectory MM/GBSA (OBC2, 3 MD replicates). L3 is ABFE with openmmtools HREX + MBAR, a COM restraint, an analytic standard-state term and co-alchemical counterions. | These are the cheapest credible method at each rung. |
| 2026-10-17 | A | Created a separate `mdbench-fe` env (OpenFE 1.12, openmmtools 0.26). Vina 1.2.7 is the only package added to `mdbench-md`. | Keeps the md solve and its pins intact. |
| 2026-10-17 | A | Ran the L3 amantadine pilot (24/21 states). It was not converged (electrostatics overlap ~0.03). | It was a pilot before any campaign. |
| 2026-10-18 | A | Dense electrostatics schedule (steps of 0.1, plus 0.95; complex 30 states, solvent 27) is the default. The pilot config keeps its old schedule pinned. | It converged amantadine (overlap ≥ 0.14, 3/5 round trips), giving −20.6 ± 0.6 against −17.19 measured. The remaining overbinding is not a schedule artefact. |
| 2026-10-18 | A | The openmmtools energy context cache is capped at one context and emptied after each leg. | Under NPT, `minimize` built one GPU context per state and ran out of memory. |
| 2026-10-18 | A | pymbar's JAX backend is forced onto the CPU (`JAX_PLATFORMS=cpu`, `engines/abfe.py`). | It preallocated 4.7 GB of VRAM, which broke the T4L complex leg. The peak is now 0.6 GB. |
| 2026-10-18 | A | Scorer bootstrap is seeded per set of systems. | A CI no longer moves when unrelated rows are added, and methods on the same ligands share resamples. CIs shifted by ≤ 0.09. |
| 2026-10-18 | A | MM/GBSA entropy variant `mmgbsa_obc2_ie` uses the second-order cumulant, chosen before scoring. The exponential form is recorded too. | Fixing the choice before scoring avoids estimator shopping. Result: CB7 ρ goes from 0.28 to 0.50, but only through set separation, and the fluctuations are beyond the reliable range. T4L is unchanged. |
| 2026-10-18 | A | The CB7 and T4L L3 campaigns are not started. | Both exceed 6 h, and the user paused to research. |

| 2026-11-13 | all | Long runs pause and resume: `mdbench run --minutes N`, `mdbench nightly`, `status.json` per run, cumulative `wall_clock_s`. | The user runs simulations overnight and uses the laptop by day. Only runners marked `pausable` take a time limit. |
| 2026-11-13 | C | Run AdK L2 unbiased r0 only (`c_adk_l2_unbiased.yml`, 100 ns) as the first nightly job. It finished 2026-11-19 after 400 + 360 min: never entered the closed box (p_closed 0.00 ± 0.10). | The user approved this one run, not the rest of item 10. |
| 2026-11-13 | A | ABFE resume was broken: `RestraintState` was a function-local class, so openmmtools could not unpickle a stored complex leg. It is now a module attribute (`engines/abfe.py`). | A paused complex leg could not be reloaded. No committed result is affected: those legs ran straight through. |
| 2026-11-28 | all | A scheduler replaces the fixed nightly queue (`docs/SCHEDULER.md`): Slurm-like CLI, per-job CPU threads / GPU share (NVIDIA MPS) / memory cap, dependencies, a knapsack DP for session budgets, `progress.json` and `mdbench watch`. `nightly` stays until the scheduler has run real work. | The user wants to run simulations on part of the laptop while using it, and to stop and continue at any time. |
| 2026-11-28 | all | `append_rows` now holds a file lock around its read-modify-write. Without it, two runs finishing at the same moment lost a row (reproduced: 24 concurrent appends kept 20). | Concurrent jobs make it likely. It could already happen with two `make run` at once; no row is missing: the committed counts (a 90, b 34, c 45) match `docs/RUNBOOK.md`. |
| 2026-12-29 | A | Item 3: the unconverged amantadine pilot row (config hash 515dab492b02) has method `abfe_hrex_mbar_pilot`. Its values are untouched; its hash is that of the original config, with the old method name. | The scorer averaged it with the converged run. L3 amantadine now scores −20.6. |
| 2026-12-29 | C | Item 6: branch C error bars are statistical only. The 0.4 kcal/mol floor stays with measured binding affinities. | The floor is the reproducibility of binding experiments; branch C compares methods within one force field. |
| 2026-12-29 | all | Item 7: the schema has `observable` and `units` (`src/mdbench/observables.py`). All 169 rows were migrated with every old value identical. | AdK is in kJ/mol, the rest in kcal/mol, and AdK's L0 "dG" is a minimised energy difference. |
| 2026-12-29 | A | The scorer reports each method's ranking minus the null's with a paired-bootstrap CI (`d_spearman`, `d_pairwise`). | Two overlapping CIs do not test a difference. |
| 2026-12-29 | A | Item 4: the CB7 overbinding does not change the L3 campaign (`docs/CB7_OVERBINDING.md`). Report mean signed error and slope beside RMSE, and subtract no offset. | It is known behaviour of fixed-charge force fields, and up to ~2 kcal/mol is the experiment's buffer. |
| 2026-12-29 | C | Item 8: corrected rows are appended under new method names (`msm_deeptime_trajboot`, `umbrella_mbar_phi_psi`); the old rows stay and are listed as superseded. | `results/` is never discarded. |
| 2026-12-29 | C | Item 9: ala2 is scored against measured αR populations (Grdadolnik 2011, 0.11; 0.04–0.18 over all sources). | It tests the force field, not the sampling. No simulation reference for ff14SB + TIP3P was found. |
| 2026-12-29 | all | Item 11: rows keep raw `wall_clock_s`; scores and plots scale throttled sessions to full GPU speed and flag them (`src/mdbench/cost.py`, `results/<branch>.sessions.jsonl`). | The cost axis compares methods, not how much of the laptop was free. |
| 2026-12-29 | all | ABFE legs and umbrella windows can run as separate scheduler jobs with a combine step: `mdbench submit --split`, `mdbench run --part / --combine` (`docs/SCHEDULER.md`). Was open item 12. The one-job path is unchanged: re-analysing the stored amantadine ABFE and ala2 umbrella runs reproduces their rows. | Lets parts share the GPU. AdK windows are chained by default, so they gain nothing until `chain_starts` is off, which is a different calculation. |
| 2026-12-29 | C | Fixed the AdK umbrella runner before its first use: it crashed when reading the first window's COLVAR, and the equilibration rows PLUMED prints before the clock reset would have been analysed. | No result is affected; the run has never been started. |

The 2026-12-29 entries: the user asked for the whole TODO list to be implemented; the option
taken in each was Claude's recommendation.

Branch B and C decisions are recorded in their intent files and commit messages
(24edc79, 4f52958, 756bbe0).

## Open — the user's call

The same questions, with options and their consequences, are laid out in
`mdbench-decisions.html`.

### Branch A
1. **CB7 L3 campaign.** Run the 14 remaining guests at about 38 h, or with a longer
   complex leg at 50–55 h?
2. **T4L L3.** About 15 h per ligand, roughly 105 h for all seven ligands. Run it, run
   a subset, or skip it?
3. Settled 2026-12-29 (the amantadine pilot row).
4. Settled 2026-12-29 (CB7 overbinding).

### Branch B
5. **AdK L3 (`b_adk_l3_pooled.yml`).** It depends on branch C's 100 ns runs, about
   12.5 h each. r0 is done (2026-11-19); r1–r4 need approval.

### Branch C (deferred since 2026-10-10)
6. Settled 2026-12-29 (noise floor).
7. Settled 2026-12-29 (`observable` and `units` columns).
8. Settled 2026-12-29 (flawed branch C rows).
9. Settled 2026-12-29 (ala2 reference).
10. AdK production runs: L2 r1–r4 about 2.1 days more (r0 done, 12.5 h), metad about
    2 days, umbrella about 2.2 days, MSM about 26 days.

### Scheduler (2026-11-28)
11. Settled 2026-12-29 (`wall_clock_s` of a throttled run).
12. Settled 2026-12-29 (ABFE legs and umbrella windows as separate jobs).
