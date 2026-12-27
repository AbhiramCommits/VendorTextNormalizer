import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from vtn.paths import out_dir as default_out_dir

# How the FDIC shortens names, written out the way companies file with the SEC.
ABBREVIATIONS = {
    "assn": "association",
    "banc": "bancorp",
    "bancorporation": "bancorp",
    "bcorp": "bancorp",
    "bcshs": "bancshares",
    "banshares": "bancshares",
    "bshrs": "bancshares",
    "bk": "bank",
    "bldg": "building",
    "cmty": "community",
    "bus": "business",
    "cnty": "county",
    "coop": "cooperative",
    "fed": "federal",
    "finl": "financial",
    "fncl": "financial",
    "intrst": "interstate",
    "natl": "national",
    "st": "state",
    "svc": "services",
    "svcs": "services",
    "svg": "savings",
    "svgs": "savings",
    "tr": "trust",
}
STATES = {
    "al": "alabama", "ca": "california", "fl": "florida", "ga": "georgia", "ky": "kentucky",
    "la": "louisiana", "md": "maryland", "nc": "north carolina", "nj": "new jersey",
    "ny": "new york", "oh": "ohio", "pa": "pennsylvania", "sc": "south carolina",
    "tn": "tennessee", "tx": "texas", "va": "virginia", "wv": "west virginia",
}  # fmt: skip
DROPPED = {
    "and", "co", "company", "corp", "corporation", "hldg", "hldgs", "holding", "holdings", "inc",
    "incorporated", "llc", "lp", "ltd", "mhc", "of", "plc", "the",
}  # fmt: skip


def normalize_name(s: str) -> str:
    """Reduces a company name to the words that identify it."""
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"[/\\](?:[a-z]{2,3}|new)[/\\]?\s*$", " ", s)  # EDGAR suffixes: "/PA/", "/NEW/", "INC/RI"
    s = re.sub(r"['\u2019.]", "", s)
    s = re.sub(r"\bb&t\b", "bank trust", s)
    s = " ".join(re.sub(r"[^\w\s]", " ", s).split())
    s = re.sub(r"\b(\w) (?=\w\b)", r"\1", s)  # "F N B" -> "FNB"
    s = re.sub(r"\b(?:of|in) ([a-z]{2})\b", lambda m: STATES.get(m[1], m[1]), s)
    s = re.sub(r"\bnational association$", "", s)
    s = re.sub(r"(?<=\w )na$", "", s)
    tokens = [t for word in s.split() for t in ABBREVIATIONS.get(word, word).split()]
    kept = [t for t in tokens if t not in DROPPED]
    return " ".join(kept or tokens)


def token_set_jaccard(s1: str, s2: str) -> float:
    """Computes the Jaccard similarity between the token sets of two strings."""
    set1 = set(s1.split())
    set2 = set(s2.split())
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)


def _entities(df: pd.DataFrame) -> dict[str, dict]:
    """Collects every name and state that a key was seen with."""
    columns = ["entity_key", "entity_name_raw"] + (["state"] if "state" in df.columns else [])
    entities: dict[str, dict] = {}
    for row in df[columns].drop_duplicates().itertuples(index=False):
        entity = entities.setdefault(row.entity_key, {"names": [], "states": set()})
        if row.entity_name_raw not in entity["names"]:
            entity["names"].append(row.entity_name_raw)
        if getattr(row, "state", ""):
            entity["states"].add(row.state)
    for entity in entities.values():
        entity["norms"] = {n for n in map(normalize_name, entity["names"]) if n}
    return entities


def build_crosswalk(df_a: pd.DataFrame, df_b: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    """Matches vendor A keys to vendor B keys by name, one to one.

    Exact names win over normalized names, which win over similar names. When both feeds
    carry a state, a match in another state is refused. If several candidates remain, the
    key is left unmatched as ``ambiguous`` instead of guessing.
    """
    a, b = _entities(df_a), _entities(df_b)
    raw_index: dict[str, set] = defaultdict(set)
    norm_index: dict[str, set] = defaultdict(set)
    token_index: dict[str, set] = defaultdict(set)
    for key, entity in b.items():
        for name in entity["names"]:
            raw_index[name].add(key)
        for norm in entity["norms"]:
            norm_index[norm].add(key)
            for token in norm.split():
                token_index[token].add(key)

    def same_state(a_key: str, keys: set) -> set:
        states = a[a_key]["states"]
        return {k for k in keys if not states or not b[k]["states"] or states & b[k]["states"]}

    def similarity(a_key: str, b_key: str) -> float:
        return max(token_set_jaccard(x, y) for x in a[a_key]["norms"] for y in b[b_key]["norms"])

    found: dict[str, tuple[str | None, str, float]] = {}
    taken: set = set()

    def settle(method: str, proposals: dict[str, dict[str, float]]) -> None:
        """Accepts proposals that are the single best choice from both sides."""
        best: dict[str, set] = {}
        for a_key, scores in proposals.items():
            top = max(scores.values())
            best[a_key] = {k for k, v in scores.items() if v == top}
        wanted: dict[str, set] = defaultdict(set)
        for a_key, keys in best.items():
            for key in keys:
                wanted[key].add(a_key)
        for a_key, keys in best.items():
            key = next(iter(keys))
            if len(keys) == 1 and len(wanted[key]) == 1:
                found[a_key] = (key, method, round(proposals[a_key][key], 4))
                taken.add(key)
            else:
                found[a_key] = (None, "ambiguous", 0.0)

    for method, index, field in (
        ("exact_name", raw_index, "names"),
        ("normalized_exact", norm_index, "norms"),
    ):
        proposals = {}
        for a_key in a:
            if a_key in found and found[a_key][0]:
                continue
            keys = set().union(*(index.get(n, set()) for n in a[a_key][field])) - taken
            keys = same_state(a_key, keys)
            if keys:
                proposals[a_key] = {k: 1.0 for k in keys}
        settle(method, proposals)

    proposals = {}
    for a_key in a:
        if a_key in found:
            continue
        tokens = {t for norm in a[a_key]["norms"] for t in norm.split()}
        keys = same_state(a_key, set().union(*(token_index.get(t, set()) for t in tokens)) - taken)
        scores = {k: similarity(a_key, k) for k in keys}
        scores = {k: v for k, v in scores.items() if v >= threshold}
        if scores:
            proposals[a_key] = scores
    settle("token_jaccard", proposals)

    rows = []
    for a_key, entity in a.items():
        b_key, method, score = found.get(a_key, (None, "unmatched", 0.0))
        rows.append(
            {
                "vendor_a_key": a_key,
                "vendor_a_name": entity["names"][-1],
                "vendor_b_key": b_key,
                "vendor_b_name": b[b_key]["names"][-1] if b_key else None,
                "match_method": method,
                "match_score": score,
            }
        )
    return pd.DataFrame(rows)


def score_crosswalk(crosswalk: pd.DataFrame, truth: dict[str, str]) -> dict:
    """Scores matches against known pairs. Keys outside ``truth`` are not judged."""
    matched = crosswalk.dropna(subset=["vendor_b_key"])
    pairs = dict(zip(matched["vendor_a_key"], matched["vendor_b_key"]))
    judged = {a: b for a, b in pairs.items() if a in truth}
    correct = sum(truth[a] == b for a, b in judged.items())
    return {
        "known_pairs": len(truth),
        "found": correct,
        "matched_to_another": len(judged) - correct,
        "precision_on_known_pairs": round(correct / len(judged), 4) if judged else None,
        "recall_on_known_pairs": round(correct / len(truth), 4) if truth else None,
    }


def resolution_report(
    crosswalk_df: pd.DataFrame,
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    out_path: Path | None = None,
    truth: dict[str, str] | None = None,
) -> dict:
    """Writes match rate, methods, leftovers and, when pairs are known, precision and recall."""
    total_a = crosswalk_df["vendor_a_key"].nunique()
    matched = crosswalk_df[crosswalk_df["vendor_b_key"].notna()]
    unmatched = crosswalk_df[crosswalk_df["vendor_b_key"].isna()]
    report = {
        "total_vendor_a_entities": total_a,
        "total_vendor_b_entities": int(df_b["entity_key"].nunique()),
        "matched_entities": len(matched),
        "unmatched_entities": len(unmatched),
        "match_rate": round(len(matched) / total_a, 4) if total_a else 0.0,
        "methods_breakdown": crosswalk_df["match_method"].value_counts().to_dict(),
        "top_unmatched_names": unmatched["vendor_a_name"].head(10).tolist(),
        "known_pairs": score_crosswalk(crosswalk_df, truth) if truth else None,
    }
    out_path = out_path or default_out_dir() / "resolution.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def harmonize_units(df: pd.DataFrame) -> pd.DataFrame:
    """Adds ``value_harmonized`` in single dollars and the unit it ended up in."""
    df = df.copy()
    unit = df["unit"].astype(str).str.upper()
    thousands, millions = unit.str.contains("THOUSANDS"), unit.str.contains("MILLIONS")
    factor = thousands.map({True: 1e3, False: 1.0}) * millions.map({True: 1e6, False: 1.0})
    df["value_harmonized"] = df["value"] * factor
    df["unit_scale_applied"] = df["unit"].where(~(thousands | millions), "USD_BASE")
    return df


def _one_value_per_day(df: pd.DataFrame) -> pd.DataFrame:
    """Averages repeated reports of the same thing, then adds up the parts of an entity.

    ``part`` marks feeds where one entity reports in several rows, such as a holding
    company with several banks.
    """
    keys = ["entity_id", "date"]
    if "part" in df.columns:
        parts = df.groupby(keys + ["part"], as_index=False).agg(
            value_harmonized=("value_harmonized", "mean"),
            unit_scale_applied=("unit_scale_applied", "first"),
            entity_name_raw=("entity_name_raw", "first"),
        )
        totals = parts.groupby(keys)["value_harmonized"].sum(min_count=1)
    else:
        parts = df
        totals = parts.groupby(keys)["value_harmonized"].mean()
    names = parts.groupby(keys).agg(
        unit_scale_applied=("unit_scale_applied", "first"),
        entity_name_raw=("entity_name_raw", "first"),
    )
    return names.assign(value=totals).reset_index()


def build_panel(df_a: pd.DataFrame, df_b: pd.DataFrame, crosswalk_df: pd.DataFrame) -> pd.DataFrame:
    """Joins both numeric feeds on (entity_id, date) in the same unit."""
    matched = crosswalk_df.dropna(subset=["vendor_b_key"])
    to_b = dict(zip(matched["vendor_a_key"], matched["vendor_b_key"]))
    df_a = harmonize_units(df_a)
    df_a["entity_id"] = df_a["entity_key"].map(to_b).fillna(df_a["entity_key"])
    df_b = harmonize_units(df_b)
    df_b["entity_id"] = df_b["entity_key"]

    side_a = _one_value_per_day(df_a).rename(columns={"value": "value_a"})
    side_b = _one_value_per_day(df_b).rename(columns={"value": "value_b"})
    panel = side_a.merge(side_b, on=["entity_id", "date"], how="outer", suffixes=("", "_b"))
    panel["entity_name_raw"] = panel["entity_name_raw"].fillna(panel.pop("entity_name_raw_b"))
    panel["unit_scale_applied"] = panel["unit_scale_applied"].fillna(panel.pop("unit_scale_applied_b"))
    panel = panel.sort_values(["entity_id", "date"]).reset_index(drop=True)

    target = default_out_dir() / "panel.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(target, index=False)
    return panel
