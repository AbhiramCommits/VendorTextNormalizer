"""Command line entry point: ``python -m vtn <step> [--feed synthetic|real|holdout]``."""

import argparse
import json
import sys
import time
from contextlib import contextmanager
from typing import Iterator

import pandas as pd

from vtn import fetch
from vtn.bench import run_benchmarks
from vtn.discrepancy import classify_discrepancies
from vtn.gen import generate
from vtn.ingest_pandas import load_vendor_a, load_vendor_b, normalize_schema
from vtn.known_pairs import pairs_from_assets
from vtn.paths import FEEDS, current_feed, out_dir, raw_dir, use_feed
from vtn.qc import EXPECTED_FAILURES, run_all
from vtn.resolve import build_crosswalk, build_panel, resolution_report
from vtn.text_features import attach_to_panel


@contextmanager
def _stage(name: str) -> Iterator[None]:
    start = time.perf_counter()
    print(f"[stage] {name} ...")
    try:
        yield
    finally:
        print(f"[stage] {name} done in {time.perf_counter() - start:.3f}s")


def _load() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        normalize_schema(load_vendor_a(raw_dir() / "vendor_a.parquet"), "vendor_a"),
        normalize_schema(load_vendor_b(raw_dir() / "vendor_b.jsonl"), "vendor_b"),
    )


def _gen(seed: int, entities: int, days: int) -> None:
    if current_feed() == "synthetic":
        print(generate(seed=seed, n_entities=entities, n_days=days))
        return
    years = fetch.YEARS[current_feed()]
    counts = fetch.fetch_numeric(raw_dir(), years)
    if current_feed() == "real":
        matched = build_crosswalk(*_load())["vendor_b_key"].dropna()
        counts |= fetch.fetch_text(raw_dir(), set(matched), years)
    out_dir().mkdir(parents=True, exist_ok=True)
    fetch.stamp(out_dir(), counts)
    print(counts)


def _resolve() -> None:
    df_a, df_b = _load()
    crosswalk = build_crosswalk(df_a, df_b)
    if current_feed() == "synthetic":
        truth = json.loads((raw_dir() / "_injected_truth.json").read_text())["pairs"]
    else:
        truth = pairs_from_assets(df_a, df_b)
    report = resolution_report(crosswalk, df_a, df_b, truth=truth)
    crosswalk.dropna(subset=["vendor_b_key"]).to_csv(out_dir() / "crosswalk.csv", index=False)
    panel = build_panel(df_a, df_b, crosswalk)
    print(f"match_rate={report['match_rate']} known_pairs={report['known_pairs']} panel_rows={len(panel)}")


def _qc() -> bool:
    passed, checks = run_all()
    for check in checks:
        expected = not check["passed"] and check["name"] in EXPECTED_FAILURES[current_feed()]
        status = "PASS" if check["passed"] else "FAIL (expected)" if expected else "FAIL"
        print(f" - {check['name']}: {status} (observed {check['observed']}, limit {check['threshold']})")
    print("QC gate passed." if passed else "QC gate failed.")
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(prog="vtn", description=__doc__)
    parser.add_argument(
        "command", choices=["gen", "bench", "resolve", "features", "qc", "report", "all"]
    )
    parser.add_argument("--feed", choices=FEEDS, default="synthetic")
    parser.add_argument("--seed", type=int, default=7, help="synthetic feed only")
    parser.add_argument("--entities", type=int, default=200, help="synthetic feed only")
    parser.add_argument("--days", type=int, default=500, help="synthetic feed only")
    args = parser.parse_args()
    use_feed(args.feed)

    steps = [args.command]
    if args.command == "all":
        steps = ["gen", "bench", "resolve", "features", "report", "qc"]
        if args.feed == "holdout":
            steps = ["gen", "resolve"]
    passed = True
    for step in steps:
        with _stage(step):
            if step == "gen":
                _gen(args.seed, args.entities, args.days)
            elif step == "bench":
                print(run_benchmarks())
            elif step == "resolve":
                _resolve()
            elif step == "features":
                print(attach_to_panel())
            elif step == "report":
                print(classify_discrepancies())
            else:
                passed = _qc()
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
