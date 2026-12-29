"""Split runs (mdbench.parts): parts + combine must give what the one-process run gives."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import yaml

from mdbench import REPO_ROOT, budget, cli, parts
from mdbench.config import load_config, run_dir
from mdbench.schema import read_results

CONFIGS = REPO_ROOT / "configs"


@pytest.fixture(autouse=True)
def _clean_budget():
    yield
    budget.stop()


def _write(path: Path, doc: dict, root: Path) -> str:
    path.write_text(yaml.safe_dump({**doc, "output": {"root": str(root)}}))
    return str(path)


def _selftest(tmp_path: Path, root: str, **st) -> str:
    doc = {
        "branch": "z", "system": "selftest", "level": "L0", "method": "split_steps",
        "selftest": {"n_parts": 3, "n_steps": 6, "step_s": 0.01, "checkpoint_every": 2, **st},
    }  # fmt: skip
    return _write(tmp_path / f"{root}.yml", doc, tmp_path / root)


def _rows(branch: str) -> list[dict]:
    return read_results(branch).to_pylist()


# ---------------------------------------------------------------- run --part / --combine


def test_parts_then_combine_equals_one_process(tmp_path, isolated_results, monkeypatch, capsys):
    whole = _selftest(tmp_path, "whole")
    want = cli.cmd_run(whole)[0]
    assert "parts" not in json.loads((run_dir(load_config(whole)) / "status.json").read_text())

    monkeypatch.setenv("MDBENCH_RESULTS_DIR", str(tmp_path / "results2"))
    cfg = _selftest(tmp_path, "split")
    rd = run_dir(load_config(cfg))
    with pytest.raises(parts.PartsError, match="p0, p1, p2"):
        cli.cmd_run(cfg, combine=True)
    for p in ("p2", "p0"):  # any order
        assert cli.main(["run", cfg, "--part", p]) == 0
    assert _rows("z") == []  # a part never appends rows
    assert cli.main(["run", cfg, "--combine"]) == 2  # p1 is missing
    assert cli.main(["run", cfg, "--part", "p1"]) == 0
    assert cli.main(["parts", cfg]) == 0
    assert capsys.readouterr().out.count("done") == 3
    got = cli.cmd_run(cfg, combine=True)[0]
    assert got["prediction"] == want["prediction"] and got["config_hash"] == want["config_hash"]
    # the row's cost includes the parts, and the status says where it came from
    st = json.loads((rd / "status.json").read_text())
    assert set(st["parts"]) == {"p0", "p1", "p2"}
    assert got["wall_clock_s"] >= st["parts_elapsed_s"] > 0.15
    assert cli.main(["run", cfg, "--part", "p1"]) == 0  # finished: nothing to do


def test_throttled_parts_count_at_full_speed(tmp_path, isolated_results, monkeypatch):
    from mdbench.cost import at_full_speed

    cfg = _selftest(tmp_path, "slow")
    monkeypatch.setenv("MDBENCH_ALLOC", json.dumps({"gpu_pct": 50}))
    for p in ("p0", "p1", "p2"):
        assert cli.main(["run", cfg, "--part", p]) == 0
    monkeypatch.setenv("MDBENCH_ALLOC", json.dumps({"gpu_pct": 0}))
    raw = cli.cmd_run(cfg, combine=True)[0]["wall_clock_s"]
    row = at_full_speed(read_results("z").to_pandas(), "z").iloc[0]
    assert row["cost_scaled"] and 0.5 * raw < row["wall_clock_s"] < 0.9 * raw


def test_whole_run_continues_a_split_one_and_counts_time_once(tmp_path, isolated_results):
    cfg = _selftest(tmp_path, "mix", n_steps=20)
    rd = run_dir(load_config(cfg))
    cli.cmd_run_part(cfg, "p0")
    assert cli.cmd_run(cfg, minutes=0.0) is None  # pauses in p1
    first = json.loads((rd / "status.json").read_text())
    assert cli.cmd_run(cfg, minutes=0.0) is None
    second = json.loads((rd / "status.json").read_text())
    assert first["parts_elapsed_s"] == second["parts_elapsed_s"] > 0.1
    assert second["elapsed_s"] - first["elapsed_s"] < 0.15  # p0's time not added again
    assert len(cli.cmd_run(cfg)) == 1


def test_part_pauses_and_resumes(tmp_path, isolated_results):
    cfg = _selftest(tmp_path, "pause")
    assert cli.main(["run", cfg, "--part", "p0", "--minutes", "0"]) == cli.EXIT_PAUSED
    rd = run_dir(load_config(cfg))
    assert json.loads((rd / "parts/p0/status.json").read_text())["state"] == "paused"
    assert not (rd / "status.json").exists()  # the run's own status is untouched
    assert cli.main(["run", cfg, "--part", "p0"]) == 0
    assert json.loads((rd / "parts/p0/status.json").read_text())["sessions"] == 2


def test_refusals_and_dependencies(tmp_path, isolated_results):
    cfg = _selftest(tmp_path, "chain", chain=True)
    with pytest.raises(parts.PartsError, match="no part"):
        cli.cmd_run_part(cfg, "../x")
    with pytest.raises(parts.PartsError, match="needs these parts first: p0"):
        cli.cmd_run_part(cfg, "p1")
    assert cli.main(["parts", str(CONFIGS / "c_ala2_l0.yml")]) == 2


def test_run_lock(tmp_path):
    with parts.run_lock(tmp_path, "a"), parts.run_lock(tmp_path, "b"):  # parts share the run
        for clash in ("a", None):
            with pytest.raises(parts.RunBusy), parts.run_lock(tmp_path, clash):
                pass
    with parts.run_lock(tmp_path), pytest.raises(parts.RunBusy), parts.run_lock(tmp_path, "a"):
        pass


# ----------------------------------------------------------------------------- ABFE legs


def _fake_leg(calls):
    def run_leg(leg, out, **kw):
        out.mkdir(parents=True, exist_ok=True)
        calls.append((leg, kw["guest_charge"], Path(kw["system_xml"]).name))
        f = {"solvent": 10.0, "complex": 30.0}[leg]
        return {
            "dF_kT": f, "ddF_kT": 0.1, "dF_kT_first_half": f, "dF_kT_second_half": f + 0.2,
            "wall_clock_s": 100.0, "gpu": f"gpu-{leg}",
        }  # fmt: skip

    return run_leg


def test_abfe_legs_as_parts(tmp_path, isolated_results, monkeypatch):
    from mdbench.engines import abfe

    doc = {"extends": str(CONFIGS / "a_cb7_l3_abfe_s1_g1.yml")}
    whole = _write(tmp_path / "w.yml", doc, tmp_path / "whole")
    calls_w: list = []
    monkeypatch.setattr(abfe, "run_leg", _fake_leg(calls_w))
    want = cli.cmd_run(whole)[0]
    monkeypatch.setenv("MDBENCH_RESULTS_DIR", str(tmp_path / "results2"))
    split = _write(tmp_path / "s.yml", doc, tmp_path / "split")
    calls: list = []
    monkeypatch.setattr(abfe, "run_leg", _fake_leg(calls))
    assert parts.part_names(load_config(split)) == ["cb7_s1_g1.solvent", "cb7_s1_g1.complex"]
    cli.cmd_run_part(split, "cb7_s1_g1.complex")
    cli.cmd_run_part(split, "cb7_s1_g1.solvent")
    got = cli.cmd_run(split, combine=True)[0]
    assert sorted(calls) == sorted(calls_w) and len(calls) == 2  # combine sampled nothing
    assert got == want  # wall clock is the sum of the legs either way
    assert got["gpu"] == "gpu-complex" and got["wall_clock_s"] == 200.0


@pytest.mark.parametrize("name", ["a_cb7_l3_abfe", "a_t4l_l3_abfe"])
def test_every_ligand_gets_two_leg_parts(name):
    from mdbench.branch_a.ladder import guest_ids

    cfg = load_config(CONFIGS / f"{name}.yml")
    assert len(parts.part_names(cfg)) == 2 * len(guest_ids(cfg))


# ----------------------------------------------------------------------- umbrella windows


def test_ala2_windows_as_parts(tmp_path, isolated_results, monkeypatch):
    """Real MD on the CPU, three short windows; the analysis must not depend on the route."""
    from mdbench.branch_c import ala2
    from mdbench.engines.md import MDResult

    doc = {
        "extends": str(CONFIGS / "c_ala2_l3_umbrella.yml"),
        "umbrella": {"n_windows": 3, "k_kj_rad2": 5.0},
        "analysis": {"reports_dir": str(tmp_path / "reports")},
        "md": {"platform": "CPU", "fallback_platform": None, "equilibration_steps": 50,
               "n_steps": 1000, "traj_interval_steps": 10, "minimize_max_iterations": 50},
    }  # fmt: skip
    split = _write(tmp_path / "s.yml", doc, tmp_path / "split")
    rd = run_dir(load_config(split))
    names = parts.part_names(load_config(split))
    assert names == ["win_000", "win_001", "win_002"]
    for n in reversed(names):
        assert cli.cmd_run_part(split, n)

    def no_md(*a, **k):
        raise AssertionError("combine must not run MD")

    monkeypatch.setattr(ala2, "run_md", no_md)
    got = cli.cmd_run(split, combine=True)
    md_s = sum(json.loads((rd / n / "window.json").read_text())["wall_clock_s"] for n in names)
    assert got and all(r["wall_clock_s"] > md_s for r in got)

    # The one-process path on the same frames: hide the part markers, replay the MD results.
    for n in names:
        (rd / n / "window.json").unlink()
    seen = []

    def replay(top, system, pos, md, d, box_vectors=None):
        seen.append((d.name, md["seed"]))
        return MDResult(**json.loads((d / "md_result.json").read_text()))

    monkeypatch.setattr(ala2, "run_md", replay)
    one = ala2.run_l3_umbrella(load_config(split), rd)
    assert seen == [(n, load_config(split)["md"]["seed"] + i) for i, n in enumerate(names)]
    key = ("system", "prediction", "uncertainty", "gpu")
    assert [[r[k] for k in key] for r in one] == [[r[k] for k in key] for r in got]


def _fake_adk(monkeypatch, starts: list):
    """AdK umbrella without the 40k-atom system: MD writes a synthetic COLVAR."""
    from openmm import Vec3, unit

    from mdbench.branch_c import adk
    from mdbench.engines import md as md_mod

    nm = unit.nanometer
    box0 = [Vec3(5, 0, 0), Vec3(0, 5, 0), Vec3(0, 0, 5)] * nm
    monkeypatch.setattr(
        adk, "build_explicit_system", lambda cfg: (None, "sys", np.zeros((4, 3)) * nm, box0)
    )
    monkeypatch.setattr(adk, "cv_groups_for", lambda p: {})
    monkeypatch.setattr(adk, "umbrella_script", lambda g, c, p: f"{c}")

    def run_md(top, system, pos, md, wd, plumed_script=None, box_vectors=None,
               extra_reporters=()):  # fmt: skip
        starts.append((wd.name, float(pos.value_in_unit(nm)[0][0]),
                       float(box_vectors[0].value_in_unit(nm)[0])))  # fmt: skip
        i = int(wd.name[1:])
        rng = np.random.default_rng(i)
        lid = np.radians(float(plumed_script)) + rng.normal(0, 0.06, 200)
        nmp = np.radians(70) + rng.normal(0, 0.1, 200)
        lines = ["#! FIELDS time theta_nmp theta_lid res.bias", " 1.0 9.0 9.0 0.0"]  # equil. row
        lines += [f" {t} {a} {b} 0.0" for t, (a, b) in enumerate(zip(nmp, lid, strict=True))]
        (wd / "COLVAR").write_text("\n".join(lines) + "\n")
        out = type("R", (), {})()
        out.gpu, out.final_positions = "fake-gpu", np.full((4, 3), i + 0.1) * nm
        out.final_box = [Vec3(5 + i / 7, 0, 0), Vec3(0, 5, 0), Vec3(0, 0, 5)] * nm
        return out

    monkeypatch.setattr(md_mod, "run_md", run_md)


@pytest.mark.parametrize("chain", [True, False])
def test_adk_windows_as_parts(tmp_path, isolated_results, monkeypatch, chain):
    starts: list = []
    _fake_adk(monkeypatch, starts)
    doc = {
        "extends": str(CONFIGS / "c_adk_l3_umbrella.yml"),
        "umbrella": {"centers_deg": [148, 144, 140], "n_boot": 10, "chain_starts": chain},
    }
    want = cli.cmd_run(_write(tmp_path / "w.yml", doc, tmp_path / "whole"))
    want_starts, starts[:] = list(starts), []
    monkeypatch.setenv("MDBENCH_RESULTS_DIR", str(tmp_path / "results2"))
    split = _write(tmp_path / "s.yml", doc, tmp_path / "split")
    if chain:
        with pytest.raises(parts.PartsError, match="w00"):
            cli.cmd_run_part(split, "w01")
    for n in ("w00", "w01", "w02"):
        cli.cmd_run_part(split, n)
    assert starts == want_starts  # every window starts where it does in one process
    got = cli.cmd_run(split, combine=True)
    assert len(starts) == 3  # no MD in the combine step
    key = ("system", "prediction", "uncertainty", "gpu", "config_hash")
    assert [[r[k] for k in key] for r in got] == [[r[k] for k in key] for r in want]
    assert all(abs(r["prediction"]) < 200 for r in got)  # the equilibration row (9 rad) is out


def test_adk_colvar_drops_superseded_rows(tmp_path):
    from mdbench.branch_c.adk import read_colvar

    rows = [(1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 2), (4, 2), (2, 3), (3, 3)]
    p = tmp_path / "COLVAR"
    p.write_text("#! FIELDS time x\n" + "\n".join(f" {t} {x}" for t, x in rows) + "\n")
    d = read_colvar(p, dedupe_time=True)
    # equilibration, the repeated restart row and rows past a crashed run's checkpoint are gone
    assert d["time"].tolist() == [0, 1, 2, 3] and d["x"].tolist() == [1, 1, 3, 3]
    assert len(read_colvar(p)["time"]) == len(rows)


# ----------------------------------------------------------------------------- scheduler


def _submit(tmp_path, monkeypatch, *args):
    monkeypatch.setenv("MDBENCH_SCHED_DIR", str(tmp_path / "sched"))
    return cli.main(["submit", *args])


def test_submit_split_jobs(tmp_path, isolated_results, monkeypatch, capsys):
    from mdbench.sched import db

    cfg = _selftest(tmp_path, "q", chain=True)
    cli.cmd_run_part(cfg, "p0")  # already done: not queued again
    args = (cfg, "--split", "--cpus", "2t", "--gpu", "50", "--est", "60m", "--time", "1h")
    assert _submit(tmp_path, monkeypatch, *args) == 0
    assert "--mem" in capsys.readouterr().out  # the hint about running side by side
    con = db.connect()
    p1, p2, comb = db.jobs(con)
    assert [j["part"] for j in (p1, p2, comb)] == ["p1", "p2", parts.COMBINE]
    assert [db.deps(j) for j in (p1, p2, comb)] == [[], [1], [1, 2]]
    assert len({j["chash"] for j in (p1, p2, comb)}) == 1
    assert p1["rundir"].endswith("/parts/p1") and p1["est_min"] == 30
    req = json.loads(comb["request"])
    assert req["gpu"] == 0 and req["time_limit_min"] is None and not comb["pausable"]
    # neither a second split nor the whole run may be queued beside it
    assert _submit(tmp_path, monkeypatch, cfg) == 2
    assert _submit(tmp_path, monkeypatch, *args) == 2


def test_old_database_gains_the_part_column(tmp_path):
    from mdbench.sched import db

    path = tmp_path / "sched.db"
    old = db._SCHEMA.replace("    part TEXT NOT NULL DEFAULT '', ", "    -- ")
    con = sqlite3.connect(path)
    con.executescript(old)
    con.execute(
        "INSERT INTO jobs (name, config, env, branch, key, chash, rundir, pausable, request, "
        "state, submitted_utc, updated_utc) "
        "VALUES ('n','c','e','z','k','h','r',1,'{}','done','','')"
    )
    con.commit()
    assert "part" not in {r[1] for r in con.execute("PRAGMA table_info(jobs)")}
    con.close()
    for _ in range(2):
        assert db.job(db.connect(path), 1)["part"] == ""


def test_split_estimates_do_not_mix_parts(tmp_path, isolated_results, monkeypatch):
    from mdbench.sched import db
    from mdbench.sched.planner import estimate

    cfg = _selftest(tmp_path, "est")
    _submit(tmp_path, monkeypatch, cfg, "--split", "--mem", "1G")
    con = db.connect()
    db.set_job(con, 1, state="done")
    con.execute(
        "INSERT INTO sessions (job_id, started_utc, started_unix, seconds, alloc) "
        "VALUES (1, '', 0, 600, '{}')"
    )
    assert estimate(con, db.job(con, 2)).source == "unknown"  # p0's time says nothing about p1
    comb = estimate(con, db.job(con, 4))
    assert comb.source == "user" and math.isfinite(comb.remaining_min)
