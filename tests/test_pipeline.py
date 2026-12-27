import io
import json

import pandas as pd
import pytest

from vtn import fetch
from vtn.bench import run_benchmarks
from vtn.cli import main
from vtn.discrepancy import date_skew, sign_errors, unit_scale_mismatches
from vtn.paths import out_dir, raw_dir, use_feed
from vtn.qc import check_unit_consistency
from vtn.text_features import MIN_WORDS, attach_to_panel, extract_doc_features, load_lexicon


@pytest.fixture(autouse=True)
def in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
    use_feed("synthetic")


def test_synthetic_feed_end_to_end(monkeypatch):
    monkeypatch.setattr("sys.argv", ["vtn", "all"])
    main()
    truth = json.loads((raw_dir() / "_injected_truth.json").read_text())
    resolution = json.loads((out_dir() / "resolution.json").read_text())["known_pairs"]
    found = json.loads((out_dir() / "discrepancies.json").read_text())
    assert resolution["precision_on_known_pairs"] == 1.0
    assert resolution["recall_on_known_pairs"] > 0.98
    assert found["discrepancy_counts"]["duplicate_rows"] >= truth["duplicate_keys"]
    assert found["discrepancy_counts"]["unit_scale_mismatch"] > 0
    qc = json.loads((out_dir() / "qc_report.json").read_text())
    assert set(qc["failed_checks"]) == {"check_distribution_drift", "check_unit_consistency"}


def test_fdic_and_sec_records_keep_names_and_units_as_served():
    bank = {"CERT": 1, "NAME": "BANK OZK", "NAMEHCR": "", "RSSDHCR": None, "STALPHCR": "", "STALP": "AR",
            "REPDTE": "20201231", "ASSET": 5}  # fmt: skip
    held = bank | {"NAMEHCR": "X BCORP", "RSSDHCR": "77", "STALPHCR": "TX"}
    alone, owned = fetch.fdic_rows([bank, held])
    assert (alone["series_id"], alone["company_name"], alone["state"]) == ("CERT1", "BANK OZK", "AR")
    assert (owned["series_id"], owned["company_name"], owned["state"]) == ("RSSD77", "X BCORP", "TX")
    fact = {"cik": 5, "entityName": "X\xa0Inc", "end": "2020-12-31", "val": 7, "accn": "n", "loc": "US-TX"}
    assert fetch.sec_rows({"uom": "USD", "data": [fact]})[0]["cik"] == "CIK0000000005"


def test_both_engines_agree_on_the_real_layout():
    use_feed("real")
    raw_dir().mkdir(parents=True)
    a = pd.DataFrame({"series_id": "RSSD1", "company_name": "X", "obs_date": "20200331", "value": [1, 2],
                      "unit": "USD_THOUSANDS", "bank_cert": [1, 2], "state": ["TX", ""]})  # fmt: skip
    a.to_parquet(raw_dir() / "vendor_a.parquet")
    b = pd.DataFrame({"cik": ["C1"], "issuer": ["X\xa0Inc"], "period": ["2020-03-31"], "val": [3000],
                      "currency": ["USD"], "state": ["US-TX"]})  # fmt: skip
    b.to_json(raw_dir() / "vendor_b.jsonl", orient="records", lines=True)
    assert run_benchmarks()["rows"] == 3


def test_text_reaches_later_quarters_and_never_earlier_ones():
    use_feed("real")
    raw_dir().mkdir(parents=True)
    out_dir().mkdir(parents=True)
    days = ["2019-12-31", "2020-03-31", "2020-06-30"]
    pd.DataFrame({"entity_id": "C1", "date": days, "value_a": 1.0}).to_parquet(out_dir() / "panel.parquet")
    filings = [
        {"cik": "C1", "filed_date": "2020-02-27", "body": "growth " * MIN_WORDS},
        {"cik": "C1", "filed_date": "2020-02-27", "body": "See Exhibit 13."},
        {"cik": "C1", "filed_date": "2020-02-27", "body": ""},
        {"cik": "C1", "filed_date": "", "body": "growth " * MIN_WORDS},
    ]
    (raw_dir() / "vendor_c.jsonl").write_text("\n".join(json.dumps(f) for f in filings))
    summary = attach_to_panel()
    assert [summary[k] for k in ("empty_sections", "too_short_to_score", "without_filing_date", "scored")] == [1] * 4
    features = pd.read_parquet(out_dir() / "panel_features.parquet")
    assert features["sentiment_score"].notna().tolist() == [False, True, True]


def test_negation_stops_at_a_comma_and_reads_contractions():
    lexicon = load_lexicon()
    assert extract_doc_features("We did not close, growth continued", lexicon)["negated_positive_count"] == 0
    for text in ("We didn't see growth", "We didn\u2019t see growth", "We can't see growth"):
        assert extract_doc_features(text, lexicon)["negated_positive_count"] == 1


def test_discrepancy_counters():
    panel = pd.DataFrame(
        {
            "entity_id": ["E1", "E1", "E1", "E2"],
            "date": ["2020-03-31", "2020-06-30", "2020-07-03", "2020-03-31"],
            "value_a": [1000.0, 5.0, None, -2.0],
            "value_b": [1.0, None, 5.0, 2.0],
        }
    )
    assert unit_scale_mismatches(panel) == 1
    assert sign_errors(panel) == 1
    assert date_skew(panel) == 1
    assert not check_unit_consistency(panel)["passed"]


def test_filing_date_is_the_one_of_the_report_for_that_fiscal_year(monkeypatch):
    recent = {
        "form": ["10-K", "10-Q", "10-K"],
        "reportDate": ["2020-12-31", "2020-03-31", "2019-12-31"],
        "filingDate": ["2021-03-01", "2020-05-01", "2020-03-02"],
    }
    old = {"form": ["10-K"], "reportDate": ["2018-12-31"], "filingDate": ["2019-03-01"]}
    pages = {
        "C1.json": {"filings": {"recent": recent, "files": [
            {"name": "old.json", "filingFrom": "2010-01-01", "filingTo": "2019-12-31"}]}},
        "old.json": old,
    }  # fmt: skip
    monkeypatch.setattr(fetch, "_open", lambda url: io.StringIO(json.dumps(pages[url.rsplit("/", 1)[1]])))
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    rows = [{"cik": "C1", "fiscal_year": year} for year in (2019, 2020, 2021)]
    fetch.add_dates(rows, (2019, 2020))
    assert [r["filed_date"] for r in rows] == ["2020-03-02", "2021-03-01", ""]
