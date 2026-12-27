"""Measures how the two numeric vendors disagree and writes the findings."""

import json

import numpy as np
import pandas as pd

from vtn.ingest_pandas import parse_date_series
from vtn.paths import current_feed, out_dir, raw_dir


def _both(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.dropna(subset=["value_a", "value_b"])


def unit_scale_mismatches(panel: pd.DataFrame) -> int:
    """Rows where one value is about a thousand or a million times the other."""
    both = _both(panel)
    both = both[(both["value_a"] != 0) & (both["value_b"] != 0)]
    power = np.log10(both["value_a"].abs() / both["value_b"].abs()).abs()
    return int((((power - 3).abs() < 0.05) | ((power - 6).abs() < 0.05)).sum())


def sign_errors(panel: pd.DataFrame) -> int:
    """Rows where the values have opposite signs."""
    both = _both(panel)
    return int((both["value_a"] * both["value_b"] < 0).sum())


def stale_values(raw_a: pd.DataFrame) -> int:
    """Observations that repeat the value of the date before in the same series."""
    keys = ["series_id"] + (["bank_cert"] if "bank_cert" in raw_a.columns else [])
    df = raw_a.assign(day=parse_date_series(raw_a["obs_date"].astype(str)))
    df = df.drop_duplicates(keys + ["day"]).sort_values(keys + ["day"])
    return int((df["value"] == df.groupby(keys)["value"].shift(1)).sum())


def date_skew(panel: pd.DataFrame, days: int = 7) -> int:
    """Vendor B dates that vendor A lacks although it has one within ``days``."""
    dated = panel.assign(day=pd.to_datetime(panel["date"])).dropna(subset=["day"])
    a = dated.loc[dated["value_a"].notna(), ["entity_id", "day"]].sort_values("day")
    b = dated.loc[dated["value_b"].notna() & dated["value_a"].isna(), ["entity_id", "day"]]
    near = pd.merge_asof(
        b.sort_values("day"),
        a.assign(near=a["day"]),
        on="day",
        by="entity_id",
        direction="nearest",
        tolerance=pd.Timedelta(days=days),
    )
    return int(near["near"].notna().sum())


def agreement(panel: pd.DataFrame) -> dict:
    """How far apart the two vendors are where both report."""
    both = _both(panel)
    both = both[(both["value_a"] > 0) & (both["value_b"] > 0)]
    gap = (both["value_b"] / both["value_a"] - 1).abs()
    return {
        "rows_with_both": len(both),
        "entities_with_both": int(both["entity_id"].nunique()),
        "within_1_percent": round(float((gap <= 0.01).mean()), 4),
        "within_5_percent": round(float((gap <= 0.05).mean()), 4),
        "median_gap": round(float(gap.median()), 4),
        "entities_over_50_percent_apart": sorted(both.loc[gap > 0.5, "entity_name_raw"].unique())[:20],
    }


def _feed_quality(raw: pd.DataFrame, value: str) -> dict:
    return {
        "rows": len(raw),
        "null_rate": round(float(raw[value].isna().mean()), 6),
        "duplicate_rate": round(float(raw.duplicated().mean()), 6),
    }


def classify_discrepancies() -> dict:
    """Counts every kind of disagreement and writes ``discrepancies.json``."""
    panel = pd.read_parquet(out_dir() / "panel.parquet")
    raw_a = pd.read_csv(raw_dir() / "vendor_a.csv")
    raw_b = pd.read_json(raw_dir() / "vendor_b.jsonl", lines=True)
    counts = {
        "unit_scale_mismatch": unit_scale_mismatches(panel),
        "sign_error": sign_errors(panel),
        "stale_value": stale_values(raw_a),
        "date_convention_skew": date_skew(panel),
        "duplicate_rows": int(raw_a.duplicated().sum() + raw_b.duplicated().sum()),
        "undated_rows": int(panel["date"].isna().sum()),
    }
    if "revision_flag" in raw_a.columns:
        counts["revision_lag"] = int((raw_a["revision_flag"] == "PRELIMINARY").sum())
    result = {
        "discrepancy_counts": counts,
        "agreement": agreement(panel),
        "vendor_a": _feed_quality(raw_a, "value"),
        "vendor_b": _feed_quality(raw_b, "val"),
    }
    if current_feed() != "synthetic":
        issuer = raw_b["issuer"]
        banks = raw_a.groupby(["series_id", "obs_date"]).size()
        result["raw_defects"] = {
            "vendor_a_holding_quarters_with_several_banks": int((banks > 1).sum()),
            "vendor_a_most_banks_in_one_holding": int(banks.max()),
            "vendor_a_series_with_several_names": int(
                (raw_a.groupby("series_id")["company_name"].nunique() > 1).sum()
            ),
            "vendor_b_rows_with_nonbreaking_space_in_name": int(issuer.str.contains("\xa0").sum()),
            "vendor_b_rows_with_state_suffix_in_name": int(
                issuer.str.contains(r"/[A-Za-z]{2,3}/?\s*$").sum()
            ),
            "vendor_b_ciks_with_several_names": int((raw_b.groupby("cik")["issuer"].nunique() > 1).sum()),
            "vendor_b_rows_not_at_quarter_end": int(
                (~raw_b["period"].str[5:].isin(["03-31", "06-30", "09-30", "12-31"])).sum()
            ),
            "vendor_b_rows_with_zero_assets": int((raw_b["val"] == 0).sum()),
        }
    (out_dir() / "discrepancies.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
