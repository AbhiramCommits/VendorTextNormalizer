"""Times the pandas and polars ingest paths on the same files."""

import json
import statistics
import time
from typing import Any, Callable

import pandas as pd
import polars as pl

from vtn.ingest_pandas import assert_paths_agree, load_vendor_a, load_vendor_b, normalize_schema
from vtn.ingest_polars import load_vendor_a_pl, load_vendor_b_pl, normalize_schema_pl
from vtn.paths import out_dir, raw_dir


def _median_seconds(run: Callable[[], Any], repeats: int = 5) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def run_benchmarks() -> dict[str, Any]:
    """Checks that both paths give the same rows, then writes the median time of each."""
    a_path, b_path = raw_dir() / "vendor_a.parquet", raw_dir() / "vendor_b.jsonl"

    def with_pandas() -> list[pd.DataFrame]:
        return [
            normalize_schema(load_vendor_a(a_path), "vendor_a"),
            normalize_schema(load_vendor_b(b_path), "vendor_b"),
        ]

    def with_polars() -> list[pl.DataFrame]:
        return [
            normalize_schema_pl(load_vendor_a_pl(a_path), "vendor_a"),
            normalize_schema_pl(load_vendor_b_pl(b_path), "vendor_b"),
        ]

    frames = with_pandas()
    for left, right in zip(frames, with_polars()):
        assert_paths_agree(left, right.to_pandas())

    pandas_time, polars_time = _median_seconds(with_pandas), _median_seconds(with_polars)
    result = {
        "rows": sum(len(f) for f in frames),
        "pandas_seconds": round(pandas_time, 4),
        "polars_seconds": round(polars_time, 4),
        "speedup": round(pandas_time / polars_time, 2),
    }
    out_dir().mkdir(parents=True, exist_ok=True)
    (out_dir() / "bench.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
