from __future__ import annotations

import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mdbench.schema import COLUMNS, SCHEMA, SchemaError, append_rows, read_results


def _row(**kw):
    row = {
        "system": "ala2",
        "observable": "population",
        "units": "dimensionless",
        "branch": "c",
        "level": "L0",
        "method": "null",
        "replicate": 0,
        "prediction": 1.5,
        "uncertainty": 0.2,
        "reference": None,
        "reference_source": None,
        "wall_clock_s": 0.01,
        "gpu": "none",
        "code_version": "abc1234",
        "config_hash": "0" * 64,
    }
    row.update(kw)
    return row


def test_columns_exact():
    assert COLUMNS == (
        "system", "observable", "units", "branch", "level", "method", "replicate",
        "prediction", "uncertainty", "reference", "reference_source", "wall_clock_s",
        "gpu", "code_version", "config_hash",
    )  # fmt: skip


def test_round_trip_and_append(isolated_results: Path):
    p = append_rows("c", [_row()])
    append_rows("c", [_row(replicate=1, reference=2.0, reference_source="doi:10.x/test")])
    assert p == isolated_results / "c.parquet"
    t = pq.read_table(p)
    assert t.schema.equals(SCHEMA, check_metadata=False)
    assert t.num_rows == 2
    df = read_results("c").to_pandas()
    assert list(df["replicate"]) == [0, 1]
    assert math.isnan(df["reference"].iloc[0]) or df["reference"].iloc[0] is None
    assert df["reference"].iloc[1] == 2.0


def test_append_rejects_duplicate_calculation(isolated_results: Path):
    append_rows("c", [_row()])
    with pytest.raises(SchemaError, match="already in"):
        append_rows("c", [_row(prediction=9.9, wall_clock_s=0.001)])
    append_rows("c", [_row(code_version="def5678")])
    assert read_results("c").num_rows == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"uncertainty": None},
        {"uncertainty": float("nan")},
        {"uncertainty": -0.1},
        {"prediction": float("inf")},
        {"level": "L7"},
        {"branch": "a"},
        {"gpu": ""},
        {"reference": 1.0, "reference_source": None},
    ],
)
def test_rejects_bad_values(isolated_results: Path, bad):
    with pytest.raises(SchemaError):
        append_rows("c", [_row(**bad)])
    assert not (isolated_results / "c.parquet").exists()


def test_rejects_wrong_columns(isolated_results: Path):
    r = _row()
    del r["uncertainty"]
    with pytest.raises(SchemaError, match="missing"):
        append_rows("c", [r])
    with pytest.raises(SchemaError, match="extra"):
        append_rows("c", [_row(notes="x")])


def test_bad_batch_writes_nothing(isolated_results: Path):
    append_rows("c", [_row()])
    with pytest.raises(SchemaError):
        append_rows("c", [_row(replicate=1), _row(uncertainty=None)])
    assert read_results("c").num_rows == 1


def _append_one(args):
    directory, i = args
    from mdbench.schema import append_rows

    append_rows("c", [_row(replicate=i, config_hash=f"h{i}")], Path(directory))


def test_concurrent_appends_lose_nothing(tmp_path: Path):
    """Runs that finish at the same moment (concurrent scheduler jobs) keep every row."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    with ctx.Pool(8) as pool:
        pool.map(_append_one, [(str(tmp_path), i) for i in range(24)])
    t = read_results("c", tmp_path)
    assert sorted(t.column("replicate").to_pylist()) == list(range(24))


def test_file_from_before_observable_and_units_is_upgraded(isolated_results: Path):
    """Old files read with the two new columns, every old value intact, and take new rows."""
    old = [_row(system="ala2.dG.alphaR"), _row(system="adk_apo_dG_closed_open")]
    legacy = SCHEMA.empty_table().drop_columns(["observable", "units"]).schema
    table = pa.Table.from_pylist(old, schema=legacy)
    isolated_results.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, isolated_results / "c.parquet")
    new = read_results("c")
    assert new.select(legacy.names).equals(table)
    assert new.column("observable").to_pylist() == [
        "free_energy_difference",
        "minimised_energy_difference",
    ]
    assert new.column("units").to_pylist() == ["kcal/mol", "kJ/mol"]
    append_rows("c", [_row(replicate=1)])
    assert pq.read_table(isolated_results / "c.parquet").schema.names == list(COLUMNS)


def test_unknown_observable_is_refused(isolated_results: Path):
    legacy = SCHEMA.empty_table().drop_columns(["observable", "units"]).schema
    isolated_results.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([_row(system="mystery")], schema=legacy)
    pq.write_table(table, isolated_results / "c.parquet")
    with pytest.raises(SchemaError, match="no observable known"):
        read_results("c")
