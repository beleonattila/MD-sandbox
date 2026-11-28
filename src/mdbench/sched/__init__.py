"""HPC-style scheduler for one laptop: jobs, resource shares, a planner, progress.

- :mod:`.resources`: CPU topology, resource requests (``--cpus 4c8t --gpu 50 --mem-leave
  8G``), presets, and how a job is launched inside its limits.
- :mod:`.db`: the SQLite state (jobs, sessions) under ``runs/sched/``.
- :mod:`.planner`: remaining-time estimates and the knapsack DP for a time budget.
- :mod:`.daemon`: the scheduler loop (``mdbench sched start``).
- :mod:`.cli`: ``submit``, ``queue``, ``watch``, ``stop``, ``resume``, ``cancel``, ...

The design and the measurements behind it are in ``docs/SCHEDULER.md``.
"""
