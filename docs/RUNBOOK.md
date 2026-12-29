# Runbook — commands that produced the committed results

These are the commands that produced every row in `results/*.parquet`, checked on
2026-10-18. On that date each row's `config_hash` was reproduced from the current
config of the same name, so rerunning a config gives the same hash.

## Setup

Use micromamba from a non-interactive shell. `make`, `ruff` and `pytest` exist only inside
the environments.

```bash
MM="$HOME/.local/bin/micromamba run -r $HOME/micromamba"
$MM -n mdbench-md make test      # 181 passed, 2 skipped (2026-10-18)
$MM -n mdbench-fe make test      # 56 passed
$MM -n mdbench-md make lint
```

`mdbench-md` runs L0–L2 and branches B and C. `mdbench-fe` runs only the L3 ABFE configs.
For ad-hoc Python outside `make`, set `PYTHONPATH=src`.

## Scheduler (since 2026-11-28)

Jobs with their own CPU/GPU/memory share, stop and resume at any time, progress with
`mdbench watch`: see `docs/SCHEDULER.md`. It has passed its tests with self-test and short
AdK jobs; no committed row has been produced through it yet. The section below is the
older way, still working.

## Splitting a run across nights

Long runs can run in time slices and continue where they stopped, so the laptop is free by
day. Added 2026-11-13. First used for AdK L2 unbiased r0: two sessions, 400 + 360 min,
finished 2026-11-19. Its nightly logs and run diagnostics are archived in
`reports/c_adk_L2_unbiased_md_r0/`.

```bash
# One config, stop at the next restart point after N minutes (exit code 75 = paused)
$MM -n mdbench-md make run CONFIG=configs/c_adk_l2_unbiased.yml MINUTES=480
# Run the same line again the next night: it continues from the checkpoint.

# A queue: edit queue/nightly.yml (see queue/nightly.example.yml), then
$MM -n mdbench-md make nightly MINUTES=480          # or: python -m mdbench nightly --minutes 480
python -m mdbench nightly --minutes 480 --dry-run   # show state and time spent per entry
```

- **Which runs pause:** AdK L2 unbiased (`c_adk_l2_unbiased*`), AdK L3 umbrella, and the
  branch A L3 ABFE configs (CB7 and T4L). Anything else ignores `--minutes` and runs to the
  end; `nightly` skips such entries. AdK L3 metadynamics cannot pause (`resume: false`).
- **Stopping early:** Ctrl-C or SIGTERM pauses cleanly too (a second Ctrl-C aborts). MD
  stops within ~50 ps of simulated time; ABFE within 5 iterations. Minimisation,
  equilibration and ABFE set-up (minutes, T4L up to ~40 min) cannot be interrupted, so
  `nightly` will not start a run with fewer than `--min-slice-minutes` (10) left.
- **ABFE restarts at checkpoints.** openmmtools resumes from the last checkpoint iteration
  (`abfe.checkpoint_interval`, 100 for CB7 and T4L), so a stop between checkpoints redoes the
  partial block (up to ~40 min for T4L at 24 s per iteration). `--grace-minutes N` lets a
  session overrun its budget by up to N minutes to reach the next checkpoint when that is
  closer. A smaller `checkpoint_interval` in the T4L config would cut the loss; it changes
  `config_hash`, so it has to be decided before any T4L row exists.
- **Bookkeeping:** each run directory gets `status.json` (state, sessions, cumulative
  seconds). `wall_clock_s` in the rows is the sum over all nights, so ladder cost plots stay
  honest. Finished means the config's rows are in `results/`.
- **Scheduling:** `scripts/systemd/mdbench-nightly.{service,timer}` start a 480-minute session
  at 23:00 and inhibit suspend while it runs. They are not installed; see the header of the
  service file. The laptop must be on mains power and awake at that time.
- **Launch the env's own Python** (`~/micromamba/envs/<env>/bin/python`) when you need to
  signal a run from outside: `micromamba run` exits on SIGTERM and takes the child with it.
  `nightly` does this itself.

## Branch A — binding affinity (`results/a.parquet`, 90 rows)

```bash
# Preparation: run once, emits no rows. Writes systems/{cb7,t4l}/prepared and prep.yml.
$MM -n mdbench-md env PYTHONPATH=src python -m mdbench.branch_a.cb7_prep configs/a_cb7_prep.yml
$MM -n mdbench-md env PYTHONPATH=src python -m mdbench.branch_a.t4l_prep configs/a_t4l_prep.yml

# L0–L2, same pattern for t4l. The _ie configs reuse the L2 frames, so run them after L2.
for c in a_cb7_l0_null a_cb7_l1_vina a_cb7_l2_mmgbsa a_cb7_l2_mmgbsa_ie; do
  $MM -n mdbench-md make run CONFIG=configs/$c.yml; done

# L3 ABFE on CB7 amantadine (g23), the only L3 rows so far
$MM -n mdbench-fe make run CONFIG=configs/a_cb7_l3_abfe_g23.yml        # pilot, 24/21 states, not converged
$MM -n mdbench-fe make run CONFIG=configs/a_cb7_l3_abfe_g23_dense.yml  # 30/27 states, converged, 2.7 h

# Scores and plots
$MM -n mdbench-md make score BRANCH=a    # writes reports/a_scores.csv
$MM -n mdbench-md make report            # writes reports/a_ladder.png and a_ranking_vs_cost.png
```

| config | rows | wall clock |
|---|---|---|
| `a_cb7_l0_null`, `a_t4l_l0_null` | 15, 7 | ~0 s |
| `a_cb7_l1_vina`, `a_t4l_l1_vina` | 15, 7 | 13–19 s per ligand |
| `a_cb7_l2_mmgbsa`, `a_t4l_l2_mmgbsa` | 15, 7 | 23–25 min per ligand (GPU) |
| `a_cb7_l2_mmgbsa_ie`, `a_t4l_l2_mmgbsa_ie` | 15, 7 | minutes total (CPU, no MD) |
| `a_cb7_l3_abfe_g23`, `a_cb7_l3_abfe_g23_dense` | 1, 1 | ~2.7 h each (GPU, ~0.5 GB VRAM) |

### Configured, not yet run (each needs approval, over 6 h)

```bash
# CB7: 14 remaining guests, ~2.7 h each, ~38 h in total
for c in configs/a_cb7_l3_abfe_s*.yml; do $MM -n mdbench-fe make run CONFIG=$c; done
# T4L: 7 ligands, ~15 h each (measured in the 2026-10-18 smoke test), ~105 h in total
for c in configs/a_t4l_l3_abfe_*.yml; do $MM -n mdbench-fe make run CONFIG=$c; done
```

L4, the ML/MM correction to the T4L ABFE (`mdbench-ml`; not run on the GPU yet). Run the smoke
test first: it measures ms per step and writes no row. Each ligand needs its L3 result.

```bash
$MM -n mdbench-ml make run CONFIG=configs/a_t4l_l4_mlmm_smoke.yml   # done 2026-12-29: 7.8 ms/step
for c in benzene toluene ethylbenzene p_xylene propylbenzene butylbenzene benzofuran; do
  $MM -n mdbench-ml make run CONFIG=configs/a_t4l_l4_mlmm_$c.yml; done
```

### Question 3, T4L cavity water (configured, not yet run)

Each run is under 6 h (~24 h in total). The L3 times are extrapolated from the T4L ABFE smoke
test, not measured. VRAM about 0.5-0.6 GB.

```bash
$MM -n mdbench-md make run CONFIG=configs/a_t4l_l2_cavity_apo.yml       # ~3.5 h
$MM -n mdbench-md make run CONFIG=configs/a_t4l_l2_cavity_benzene.yml   # ~2.3 h
for n in 1 2 3 4; do $MM -n mdbench-fe make run CONFIG=configs/a_t4l_l3_cavity_water$n.yml; done  # ~4.5 h each
$MM -n mdbench-md make run CONFIG=configs/a_t4l_l3_cavity_shift.yml     # seconds, after waters 1-4
$MM -n mdbench-md env PYTHONPATH=src python scripts/q3_page.py          # any time: unfinished runs stay empty
```

### Test runs that do not touch `results/`

Put a temporary config at `configs/_tmp_<name>.yml`. It has to sit in `configs/`
because `extends` resolves relative to that directory. Set `output.root` in it to a
scratch directory, and run with `MDBENCH_RESULTS_DIR=<scratch>`. Delete the temporary
config afterwards. The T4L smoke test was run this way with a short iteration count.

## Branch B — conformational change, AdK (`results/b.parquet`, 34 rows)

```bash
for c in b_adk_l0_null b_adk_l0_anm b_adk_l1_nma b_adk_l2_pca b_adk_l2_pca_r1 b_adk_l2_pca_r2 b_adk_l2_pooled; do
  $MM -n mdbench-md make run CONFIG=configs/$c.yml; done
$MM -n mdbench-md make score BRANCH=b
```

Not run: `b_adk_l3_pooled.yml`. It pools branch C's 5 × 100 ns AdK runs, of which only
r0 exists (2026-11-19).

## Branch C — conformational distributions (`results/c.parquet`, 45 rows)

```bash
for c in c_ala2_l0 c_ala2_l1 c_ala2_l2 c_ala2_l3_metad c_ala2_l3_umbrella c_ala2_l3_msm \
         c_ala2_l3_umbrella_2d c_ala2_l3_umbrella_2d_long c_ala2_l3_msm_trajboot; do
  $MM -n mdbench-md make run CONFIG=configs/$c.yml; done
$MM -n mdbench-md env PYTHONPATH=src python -m mdbench.branch_c.adk prep configs/c_adk_prep.yml
for c in c_adk_l0 c_adk_l1; do $MM -n mdbench-md make run CONFIG=configs/$c.yml; done
# AdK L2 r0, 100 ns, 12.5 h over two nights (queue/nightly.yml); then its figure
$MM -n mdbench-md make nightly MINUTES=480
$MM -n mdbench-md python scripts/plot_adk_l2.py runs/c/adk/L2-unbiased_md-r0-f8eb73eaf3de \
    -o reports/c_adk_L2_unbiased_md_r0.png
$MM -n mdbench-md env PYTHONPATH=src python -m mdbench export-motion \
    runs/c/ala2/L2-md_histogram-r0-b3c7163251e5/rep_2 runs/c/ala2/L3-wtmetad_reweight-r0-0cfdc6ec0a11/rep_<n> \
    -o mdbench-motion.json   # viewer data for mdbench-motion.html
```

`make score BRANCH=c` compares the ala2 αR population with experiment; the AdK rows have no
reference. Of the AdK production
runs only L2 r0 (`c_adk_l2_unbiased.yml`) has run: p_closed 0.00 ± 0.10, θNMP 70.7 ± 1.1°,
θLID 133.6 ± 2.0°, 45,048 s at about 193 ns/day. Replicates r1–r4 and the L3 runs
(`c_adk_l3_*`) are configured but not started (see `docs/DECISIONS.md`).

## Pages

The repo copy of the overview page is `mdbench-overview.html`, served by GitHub Pages
from `main`. Its embedded `const DATA=` holds branch A's scores, regenerated from
`reports/a_scores.csv`, so update it after rescoring. `mdbench-motion.html` holds the
user's own uncommitted edits.

`mdbench-decisions.html` is an interactive sheet of the open questions in
`docs/DECISIONS.md`, with the options, their GPU cost and what each answers. It is the
artifact https://claude.ai/artifact/WBd49c5ghQHLmJn9yWjZ2P with the same three header
lines as the overview prepended. Update both when a decision is made or a run changes the
estimates.

## Branch D — enzymatic properties (`results/d.parquet`, staged)

Rows are **not** in `results/d.parquet` yet: this session's runs were written to a staging
directory for the parent session to merge (`runs/_staged/branch_d/d.parquet`, 4 rows).

```bash
MM="~/.local/bin/micromamba run -r ~/micromamba"
# Build the two KSI variants that have a verified reference (CPU, ~45 s each)
$MM -n mdbench-md python -m mdbench.branch_d.ksi_prep configs/d_ksi_prep.yml
# L0 null and L1 static field (CPU, seconds)
for c in d_ksi_l0_null d_ksi_l1_static; do $MM -n mdbench-md make run CONFIG=configs/$c.yml; done
# Chorismate mutase: structure survey only, no system is built (CPU, seconds)
$MM -n mdbench-md python -m mdbench.branch_d.cm_prep configs/d_cm_prep.yml
```

### Configured, not yet run

```bash
# L2: field from short MD, 2 variants x 3 replicates of 2 ns, ~25k atoms.
# GPU, well under the 6 h ask-first threshold; ~1 GB VRAM. Writes full-system frames
# (md.xtc_selection: all), so expect a few hundred MB under runs/d/ksi.
$MM -n mdbench-md make run CONFIG=configs/d_ksi_l2_md.yml
```

Branch D cannot be scored beyond these two variants: the rest of the published variant
series needs table S2 of doi:10.1126/science.1259802, which has not been retrieved. The
chorismate mutase half is blocked on a multi-chain protein preparation, because the BsCM
active site sits at a subunit interface (`systems/cm/prep.yml`).

