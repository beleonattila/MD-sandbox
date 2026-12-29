# Scheduler: run jobs on a share of the laptop, stop and continue at any time

Added 2026-11-28 (`src/mdbench/sched/`). It replaces the fixed nightly queue
(`mdbench nightly`, still there until the scheduler has run real work). Every job runs inside
the resources it asked for, reports its progress, and pauses cleanly whenever you, its time
limit or a session budget says so. Running the same job again continues from its last
restart point.

Run everything from an activated `mdbench-md` env (or prefix with `micromamba run -n
mdbench-md`). Jobs themselves run in the env their config needs (ABFE → `mdbench-fe`).

## Quick start

```bash
mdbench resources                       # cores, memory, GPU, presets
mdbench submit configs/<name>.yml --cpus 4c8t --gpu 100 --mem-leave 8G --start
mdbench watch                           # live progress; Ctrl-C leaves, the job keeps going
mdbench stop <id>                       # pause at the next restart point
mdbench resume <id> [--time 2h] [--cpus 8t --gpu 50 ...]   # continue, optionally resized
mdbench queue                           # all jobs, one line each
mdbench acct [<id>]                     # every session: when, how long, with what, outcome
mdbench sched stop                      # pause everything and stop the scheduler
```

Plain-language requests and what they become:

| request | command |
|---|---|
| "4 cores 8 threads, GPU 100 %, leave me 8 GB, no time limit" | `submit X --cpus 4c8t --gpu 100 --mem-leave 8G --start` |
| "full throttle for 415 minutes" | `submit X --preset full --time 415m --start` |
| "in the background while I browse" | `submit X --preset background --start` |
| "these three overnight, until 7:30" | submit each, then `sched start --until 07:30` |

## Resources and how they are enforced

All without root, measured on this laptop on 2026-11-28.

| flag | meaning | enforcement | measured |
|---|---|---|---|
| `--cpus` | which hardware threads (grammar below) | CPU affinity, inherited by every thread | job saw exactly its threads |
| `--mem 12G` / `--mem-leave 8G` | hard cap / keep this much free for you | user systemd scope, `MemoryMax`, no swap | over the cap only that job is killed (exit 137); the scheduler reports it |
| `--gpu 50` | share of the GPU's compute units | NVIDIA MPS client, `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` | 50 % → 55 % speed, 25 % → 23 % (49k-atom water box); AdK 110 ns/day at 50 % vs 192 at 100 % |
| `--vram 2G` | VRAM cap (default 5 GB × share, at least 1 GB) | `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` (shares below 100 % only) | a 64 MB cap makes OpenMM fail at start, 2 GB runs normally |
| `--gpu 0` | no GPU | `CUDA_VISIBLE_DEVICES=""` | |
| `--nice` | CPU priority, 0–19 (default 10) | `setpriority` | |
| `--on-battery` | `pause` (default) or `run` | pauses on battery, continues on mains | |
| `--time 415m` | time limit for this start | `mdbench run --minutes` | |

CPU threads on this machine: 6 P-cores (threads 0–11, two per core) and 8 E-cores (12–19).

```
all     every thread           8 / 8t   8 threads, E-cores first (gentlest on the desktop)
4c      4 cores, all threads   4c8t     4 P-cores with both threads; 4c4t one per core
6e/2p   E-cores / P-cores      0-7,12   exactly these threads
```

Presets (flags override them): `full` = all threads, 100 % GPU, 5 GB VRAM, leave 2 GB,
nice 0. `background` = the 8 E-cores, 50 % GPU, leave 8 GB, nice 19.

Notes:
- MPS runs only while a job has a share below 100 %; the scheduler starts and stops it
  (state in `runs/sched/mps/`). At 100 % there is no MPS and no overhead (214 vs 216 ns/day).
- The display runs on the integrated GPU, so a GPU job barely affects the desktop. Heat,
  fans and the CPU are what you notice.
- A "leave 8 GB" promise holds for every job: while it runs, all jobs together stay below
  total − 8 GB. The last 1 GB is never handed out.
- Several jobs can run at once if their threads are disjoint and their GPU shares, VRAM caps
  and memory fit. A running job is never moved or resized.

## Splitting one run into several jobs

ABFE legs and umbrella windows can run as separate jobs, side by side at partial GPU shares:

```bash
mdbench parts configs/a_cb7_l3_abfe_s1_g1.yml          # the parts, and which are done
mdbench submit configs/a_cb7_l3_abfe_s1_g1.yml --split --cpus 4t --gpu 50 --mem 4G --start
```

This queues one job per unfinished part, plus a combine job (no GPU, minutes) that waits for all
of them and appends the rows. The config, its hash, the run directory and the numbers are the
same as for one job. Without the scheduler: `mdbench run CONFIG --part NAME` for each part, then
`mdbench run CONFIG --combine`. `mdbench run CONFIG` alone still does everything, and also
finishes a run that was split halfway.

| runner | parts | side by side? |
|---|---|---|
| ABFE (`abfe_hrex_mbar`) | `<ligand>.solvent`, `<ligand>.complex` | yes |
| ala2 umbrella (`umbrella_mbar_phi`) | `win_000` … | yes; a part cannot pause |
| AdK umbrella (`umbrella_theta_lid`) | `w00` … | only with `umbrella.chain_starts: false`. By default each window starts from the end of the one before, so the jobs queue behind each other. Turning chaining off is a different calculation (new `config_hash`) |

- Resources are per part; `--est` is for the whole run. Use `--mem`, not `--mem-leave`: the
  latter hands the first job all the memory that is left, so the parts would run in turn.
- Each part keeps its own `status.json` and `progress.json` in `<run dir>/parts/<part>/`.
- `wall_clock_s` is the summed time of the parts, not the shorter time you waited. Parts that
  shared the GPU each ran slower, so the sum overstates the cost (`docs/DECISIONS.md` item 11).
  Each part's allocations are kept in the combined `status.json` (`parts`).
- A failed part leaves the combine job `held`: resume the part, then `mdbench release` the
  combine job.
- Two processes never work on the same part, nor on a whole run and its parts: the second is
  refused.

## Stopping, limits and what is lost

| event | what happens | lost |
|---|---|---|
| `mdbench stop`, `sched stop`, Ctrl-C on a run, time limit, battery | SIGTERM → the engine writes its restart point and exits | nothing (MD stops within ~50 ps; ABFE at its checkpoint or within 5 iterations) |
| kill -9, crash, power cut | the scheduler re-queues the job; it resumes from its last checkpoint | work since the checkpoint (AdK L2: ≤ 1 ns ≈ 7.5 min; ABFE: ≤ 100 iterations) |
| the scheduler itself dies | jobs keep running in their own sessions; the next `sched start` adopts them | nothing |
| set-up (minimise, equilibrate, ABFE set-up) | cannot be interrupted; the stop happens right after it | minutes |

A job that dies three times in a row without progress is marked failed. Restarting costs about a
minute for MD (context, checkpoint load) and up to ~40 min for T4L ABFE (set-up + the
partial checkpoint block), so fewer, longer sessions are cheaper than many short ones.

After a stop or a time limit, the job is `paused` and waits for `mdbench resume`. After
`sched stop`, a session budget or battery, it is `pending` and continues automatically on
the next start.

## Progress

Engines write `progress.json` in the run dir at the points where they already check for a
stop request: overall fraction, stage (ABFE guest/leg, umbrella window), work done in the
engine's unit, the last point safe on disk, and phase. `mdbench watch` adds the throughput,
the ETA, what a crash would cost now, and live CPU/memory/GPU use:

```
JOB 1  adk-gpu-test  RUNNING  cpus 12-13 · GPU 50% · mem cap 14.7 GB (using 0.2)
  overall    ████████░░░░░░░░░░░░  43.3%  0.13 / 0.3 ns    ETA Sat 15:45 (2 min left, measured now)
  checkpoint last safe point 0.1 ns · lost on a crash: 0.03 ns ≈ 24 s · a stop you request loses nothing
  session    #1 · phase production · this session 2 min of limit none · cumulative 2 min
  throughput 110 ns/day (this session)
```

## Session budgets and the planner

`mdbench sched start --minutes 480` (or `--until 07:30`) gives the scheduler a window.
`mdbench plan --minutes 480` shows what it would do without running anything. For each
lane (GPU jobs, CPU-only jobs) a knapsack DP chooses which jobs to finish and which one to
run partially (it goes last and pauses at the end of the window), maximising
Σ 2^priority × (minutes of work + 60 if the job finishes). Estimates come from measured
progress, then from an earlier finished job with the same `config_hash`, then from
`submit --est`. The plan is recomputed after every job ends. `--min-slice` (default 60 min)
keeps a job from starting in the last few minutes of a window. Without a budget, jobs start
by priority, then submission order, whenever their resources are free.

## Files

`runs/sched/`: `sched.db` (jobs, sessions), `daemon.log`, `logs/job-<id>.log`, `daemon.pid`,
`mps/`. Like everything in `runs/` it is disposable: run directories resume without it.
`make clean-runs` refuses while the scheduler runs. Each run's `status.json` keeps a
`history` of its sessions with their allocations (`MDBENCH_ALLOC`).

## Reliability checks

Done 2026-11-28 with the self-test job (`configs/z_selftest.yml`, branch z: refuses to run
unless `MDBENCH_RESULTS_DIR` points to a scratch dir) and one short AdK MD job:

- [x] CPU pinning, niceness, thread variables, hidden GPU (`tests/test_sched.py`)
- [x] memory cap kills only the job and is reported as such
- [x] GPU share via MPS, VRAM cap, MPS started and stopped on demand (AdK 300 ps: 50 %, stop,
      resume at 100 %, finished; 110 → 192 ns/day)
- [x] stop / resume / time limit / three sessions give the same result as one uninterrupted
      run (hash chain, exact)
- [x] kill -9 of the job: re-queued, resumed from its checkpoint, same result
- [x] kill -9 of the scheduler: the job keeps running and is adopted by the next scheduler
- [x] `sched stop` pauses and re-queues everything; the next start continues
- [x] two jobs at once on disjoint threads; a third waits for free threads
- [x] dependencies (`--after`); a failed dependency holds the dependants
- [x] session budget: the plan finishes what fits, the rest pauses at the end
- [x] concurrent result writes lose nothing (lock in `schema.append_rows`; the bug was real)
- [x] split run: three parts side by side, one stopped and resumed, combine gives the same number
      as one process (self-test job, 2026-12-29)
- [ ] two ABFE legs side by side on the GPU
- [ ] a real overnight session under the scheduler, with `watch` checked in the morning
- [ ] battery pause (unplug the charger during a self-test job)
- [ ] a reboot in the middle of a job

`make test` runs the fast checks; `pytest -m slow tests/test_sched.py` runs the end-to-end
ones (~3 min). Open question: `docs/DECISIONS.md` item 11.
