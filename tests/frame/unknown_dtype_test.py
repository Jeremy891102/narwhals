from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import narwhals as nw

if TYPE_CHECKING:
    from narwhals.typing import TimeUnit


@pytest.mark.parametrize("unit", ["Y", "Q", "M", "W", "D", "h", "m"])
def test_unknown_ibis_interval(unit: str) -> None:
    pytest.importorskip("ibis")
    import ibis
    import ibis.expr.datatypes as dt
    from ibis.common.temporal import IntervalUnit

    native = ibis.table(
        {"unknown": dt.Interval(unit=IntervalUnit(unit)), "known": "int64"}
    )
    frame = nw.from_native(native)

    assert frame.collect_schema() == {"unknown": nw.Unknown, "known": nw.Int64}
    assert frame.select("unknown").collect_schema() == {"unknown": nw.Unknown}
    assert frame.select("known").collect_schema() == {"known": nw.Int64}


@pytest.mark.parametrize("dtype", ["period[M]", "interval[int64]", "complex128"])
def test_unknown_pandas_dtype(dtype: str) -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    native = pd.DataFrame(
        {"unknown": pd.Series(dtype=dtype), "known": pd.Series(dtype="int64")}
    )
    frame = nw.from_native(native)

    assert frame.collect_schema() == {"unknown": nw.Unknown, "known": nw.Int64}
    assert frame.select("unknown").schema == {"unknown": nw.Unknown}
    assert frame.select("known").schema == {"known": nw.Int64}


@pytest.mark.parametrize("dtype", ["large_binary", "fixed_size_binary", "decimal256"])
def test_unknown_pyarrow_dtype(dtype: str) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    native_dtypes: dict[str, pa.DataType] = {
        "large_binary": pa.large_binary(),
        "fixed_size_binary": pa.binary(2),
        "decimal256": pa.decimal256(40),
    }
    native = pa.table(
        {"unknown": pa.array([None], type=native_dtypes[dtype]), "known": pa.array([1])}
    )
    frame = nw.from_native(native)

    assert frame.collect_schema() == {"unknown": nw.Unknown, "known": nw.Int64}
    assert frame.select("unknown").schema == {"unknown": nw.Unknown}
    assert frame.select("known").schema == {"known": nw.Int64}


@pytest.mark.parametrize(
    "value",
    [
        "'550e8400-e29b-41d4-a716-446655440000'::UUID",
        "'101'::BIT",
        "'12:00:00+01:00'::TIMETZ",
    ],
    ids=["uuid", "bit", "timetz"],
)
def test_unknown_duckdb_dtype(value: str) -> None:
    pytest.importorskip("duckdb")
    import duckdb

    native = duckdb.sql(f"SELECT {value} AS unknown, 1::BIGINT AS known")
    assert native is not None
    frame = nw.from_native(native)

    assert frame.collect_schema() == {"unknown": nw.Unknown, "known": nw.Int64}
    assert frame.select("unknown").collect_schema() == {"unknown": nw.Unknown}
    assert frame.select("known").collect_schema() == {"known": nw.Int64}


def test_unknown_polars_dtype() -> None:
    pytest.importorskip("polars")
    import polars as pl

    native = pl.DataFrame({"unknown": pl.Series([None], dtype=pl.Null), "known": [1]})
    frame = nw.from_native(native)

    assert frame.collect_schema() == {"unknown": nw.Unknown, "known": nw.Int64}
    assert frame.select("unknown").schema == {"unknown": nw.Unknown}
    assert frame.select("known").schema == {"known": nw.Int64}


@pytest.mark.parametrize("dtype", ["uuid", "json"])
def test_unknown_ibis_dtype(dtype: str) -> None:
    pytest.importorskip("ibis")
    import ibis

    native = ibis.table({"unknown": dtype, "known": "int64"})
    frame = nw.from_native(native)

    assert frame.collect_schema() == {"unknown": nw.Unknown, "known": nw.Int64}
    assert frame.select("unknown").collect_schema() == {"unknown": nw.Unknown}
    assert frame.select("known").collect_schema() == {"known": nw.Int64}


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_supported_ibis_interval(unit: TimeUnit) -> None:
    pytest.importorskip("ibis")
    import ibis
    import ibis.expr.datatypes as dt
    from ibis.common.temporal import IntervalUnit

    native = ibis.table({"duration": dt.Interval(unit=IntervalUnit(unit))})

    assert nw.from_native(native).collect_schema() == {"duration": nw.Duration(unit)}
