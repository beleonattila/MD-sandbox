# CLAUDE.md — mdbench

A method-ladder benchmark. Every scientific question in this repo is answered at
several levels of rigour (L0–L4, see `docs/LADDER.md`) against systems with
published experimental data. The output is not a prediction — it is a comparison
of methods against ground truth, including where extra rigour stops paying.

## Hardware ceiling

Single NVIDIA RTX 4050 Laptop GPU, **6 GB VRAM**, 24 GB system RAM, native Ubuntu.
Before proposing any method, state its VRAM footprint. Anything that needs more
than ~5 GB does not run here. Full-system ML potentials do not fit — ML/MM with a
ligand-sized ML region does.

## Environments

Never install into `base`. Three environments, activated per tier:

```bash
micromamba activate mdbench-md    # L1–L3: openmm, openmm-plumed, ambertools, openff, mdanalysis
micromamba activate mdbench-fe    # L3 alchemy only: openfe and its pinned ecosystem
micromamba activate mdbench-ml    # L4 only: torch, mace-torch, openmm-ml, xtb
```

`mdbench-ml` was built 2026-12-29. Do not add torch to
`mdbench-md` — it drags in a second CUDA runtime and breaks the solve.

## Non-negotiable rules

1. **L0 before L3.** No branch may run an expensive level before its null baseline
   exists and has a recorded score. The null model is the thing to beat.
2. **One tidy row per calculation**, appended to `results/<branch>.parquet`:
   `system, observable, units, branch, level, method, replicate, prediction, uncertainty,
   reference, reference_source, wall_clock_s, gpu, code_version, config_hash`.
   Engines emit this schema or they are not finished.
3. **`runs/` is disposable, `results/` is not.** Trajectories are regenerable from
   a config; parquet rows are the product. `runs/` is gitignored.
4. **Never quote precision beyond the experimental noise floor** (~0.4 kcal/mol for
   binding free energies). Report uncertainty on every prediction, always. The floor is for
   comparison with measured binding affinities; branch C errors are statistical only.
5. **TEM-1 work is scoped to reproducing published variant effects.** Do not build
   forward prediction or ranking of novel resistance mutations against clinical
   inhibitors. See `intent/A-binding-affinity.md` and `docs/SYSTEMS.md`.
6. **Ask before** starting a run estimated over 6 hours, or any action that spends
   money on rented compute.

## Commands

```bash
make env            # solve and create the environments from env/*.yml
make test           # pytest: energy conservation, schema, round-trips
make run CONFIG=configs/<name>.yml [MINUTES=n]   # MINUTES: pause after n min, rerun to continue
make nightly MINUTES=n   # work through queue/nightly.yml inside n minutes (docs/RUNBOOK.md)
python -m mdbench submit CONFIG --cpus 4c8t --gpu 100 --mem-leave 8G --start   # scheduler
python -m mdbench queue | watch | stop ID | resume ID | sched stop      # docs/SCHEDULER.md
make score BRANCH=<a|b|c|d>
make report         # ladder plots from results/*.parquet
make clean-runs     # delete trajectories, keep results/
```

## Style

Python 3.11+, ruff for lint and format, pytest. Type hints on public functions.
Configs are YAML; nothing that changes a result is hardcoded in a script.
Every run writes its resolved config next to its output.

## Version pins

Set in `env/*.yml`, `mdbench-md` solved 2026-10-10: OpenMM 8.4 · openmm-plumed 2.1 · PLUMED 2.9
· cuda-version 13.2 · openmm-ml 1.5 · OpenFE 1.12 · OpenFF Sage 2.3.0 · MACE-OFF24(M). Do not
upgrade mid-benchmark — a version change invalidates comparisons. Record `code_version` per row.

OpenMM is 8.4, not 8.5.x, because openmm-plumed 2.1 (newest) is only built for OpenMM 8.4 /
PLUMED 2.9. `cuda-version` must not exceed the driver's CUDA (`nvidia-smi`, currently 13.2):
a newer NVRTC fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. `mdbench-fe` was solved
2026-10-17 (OpenFE 1.12.0, openmmtools 0.26.0, same OpenMM 8.4 and cuda-version 13.2);
`mdbench-md` gained one leaf package that day (vina 1.2.7, branch A docking). `mdbench-ml`
was solved 2026-12-29: same OpenMM 8.4, but cuda-version 12.9, because no openmm-torch build
pairs OpenMM 8.4 with CUDA 13; mace-torch 0.3.17 comes from pip (`env/mdbench-ml.pip.txt`). Exact builds are in `env/*.lock.txt`.
