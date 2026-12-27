import pandas as pd
import pytest

from vtn.known_pairs import pairs_from_assets
from vtn.resolve import (
    build_crosswalk,
    build_panel,
    normalize_name,
    resolution_report,
    score_crosswalk,
)

def test_resolve_crosswalk(tmp_path):
    df_a = pd.DataFrame({
        "entity_key": ["SER_0001", "SER_0002"],
        "entity_name_raw": ["Acme Corp Inc", "Globex Corporation"]
    })
    df_b = pd.DataFrame({
        "entity_key": ["CIK000000001", "CIK000000002"],
        "entity_name_raw": ["Acme Corp", "Globex Corp"]
    })
    cw = build_crosswalk(df_a, df_b, threshold=0.5)
    assert len(cw) == 2
    rep = resolution_report(cw, df_a, df_b, out_path=tmp_path / "resolution.json")
    assert rep['match_rate'] >= 0.5
    assert rep["known_pairs"] is None
    assert (tmp_path / "resolution.json").exists()


def names(*pairs, state=None):
    df = pd.DataFrame(pairs, columns=["entity_key", "entity_name_raw"])
    return df.assign(state=state) if state else df


@pytest.mark.parametrize(
    ("fdic", "sec"),
    [
        ("EAST WEST BCORP INC", "EAST WEST BANCORP,\xa0INC."),
        ("PINNACLE FINL PARTNERS INC", "Pinnacle Financial Partners Inc."),
        ("CADENCE BCORP", "Cadence Bancorporation"),
        ("F N B CORP", "FNB CORP/PA/"),
        ("CITIZENS FINANCIAL GROUP INC", "CITIZENS FINANCIAL GROUP INC/RI"),
        ("FIDELITY D&D BCORP INC", "FIDELITY D & D BANCORP, INC."),
        ("PEOPLES BCORP OF NC INC", "Peoples Bancorp of North Carolina, Inc."),
    ],
)
def test_real_name_variants_reduce_to_the_same_words(fdic, sec):
    assert normalize_name(fdic) == normalize_name(sec)


def test_same_name_in_another_state_is_refused():
    a, b = names(("A1", "First Bancorp"), state="ME"), names(("B1", "First Bancorp"), state="NC")
    assert build_crosswalk(a, b)["vendor_b_key"].isna().all()


def test_two_candidates_are_left_open():
    a = names(("A1", "FFBW MHC"), ("A2", "FFBW INC"))
    cw = build_crosswalk(a, names(("B1", "FFBW, Inc. /MD/")))
    assert cw["vendor_b_key"].isna().all()
    assert set(cw["match_method"]) == {"ambiguous"}


def test_score_counts_wrong_and_missing_matches():
    cw = pd.DataFrame({"vendor_a_key": ["A1", "A2", "A3"], "vendor_b_key": ["B1", "B9", None]})
    score = score_crosswalk(cw, {"A1": "B1", "A2": "B2", "A3": "B3"})
    assert (score["found"], score["matched_to_another"]) == (1, 1)
    assert score["precision_on_known_pairs"] == 0.5


def test_banks_of_one_holding_are_added_and_repeats_are_not(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = pd.DataFrame(
        {
            "entity_key": "A1",
            "entity_name_raw": "Holding",
            "date": "2020-03-31",
            "value": [10.0, 10.0, 5.0],
            "unit": "USD_THOUSANDS",
            "part": ["1", "1", "2"],
        }
    )
    b = a.drop(columns="part").iloc[:1].assign(entity_key="B1", value=15000.0, unit="USD")
    cw = pd.DataFrame({"vendor_a_key": ["A1"], "vendor_b_key": ["B1"]})
    row = build_panel(a, b, cw).iloc[0]
    assert row["value_a"] == row["value_b"] == 15000.0


def test_pairs_from_assets_ignore_names():
    days = ["2019-03-31", "2019-06-30", "2019-09-30", "2019-12-31"]
    a = pd.DataFrame({"entity_key": "A1", "date": days, "value": [100.0, 110, 120, 130], "unit": "USD_THOUSANDS", "state": "OH"})
    good = a.assign(entity_key="B1", value=a["value"] * 1005, unit="USD")
    other = good.assign(entity_key="B2", value=good["value"] * 2)
    assert pairs_from_assets(a, pd.concat([good, other])) == {"A1": "B1"}
