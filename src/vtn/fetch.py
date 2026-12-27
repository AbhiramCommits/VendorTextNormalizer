"""Downloads real public feeds into the raw layout that the pipeline reads.

- Vendor A: FDIC BankFind quarterly call reports, total assets per bank.
- Vendor B: SEC XBRL "frames", total assets per registrant.
- Vendor C: item 7 (MD&A) of 10-K filings from EDGAR-CORPUS on Hugging Face.

None of them needs a key. Values, names and dates are written exactly as served.
"""

import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

USER_AGENT = "VendorTextNormalizer/0.1"
YEARS = {"real": (2019, 2020), "holdout": (2012, 2013)}
QUARTER_ENDS = {1: "0331", 2: "0630", 3: "0930", 4: "1231"}

FDIC_URL = "https://api.fdic.gov/banks/financials"
FDIC_FIELDS = "CERT,NAME,NAMEHCR,RSSDHCR,CITYHCR,STALPHCR,STALP,REPDTE,ASSET"
SEC_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/Assets/USD/CY{year}Q{quarter}I.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
CORPUS_URL = "https://huggingface.co/datasets/eloukas/edgar-corpus/resolve/main/{year}/{split}.jsonl"


def _open(url: str) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            return urllib.request.urlopen(request, timeout=120)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fdic_rows(records: list[dict]) -> list[dict]:
    """Maps FDIC records to vendor A rows. Banks without a holding company stand for themselves."""
    rows = []
    for record in records:
        holding = str(record.get("RSSDHCR") or "").strip()
        has_holding = holding not in ("", "0")
        rows.append(
            {
                "series_id": f"RSSD{holding}" if has_holding else f"CERT{record['CERT']}",
                "company_name": record["NAMEHCR"] if has_holding else record["NAME"],
                "obs_date": record["REPDTE"],
                "value": record["ASSET"],
                "unit": "USD_THOUSANDS",
                "bank_cert": record["CERT"],
                "state": (record["STALPHCR"] if has_holding else record["STALP"]) or "",
            }
        )
    return rows


def sec_rows(frame: dict) -> list[dict]:
    """Maps one SEC frame to vendor B rows."""
    return [
        {
            "cik": f"CIK{fact['cik']:010d}",
            "issuer": fact["entityName"],
            "period": fact["end"],
            "val": fact["val"],
            "currency": frame["uom"],
            "state": fact.get("loc", ""),
            "accession": fact["accn"],
        }
        for fact in frame["data"]
    ]


def _corpus(year: int) -> Iterator[dict]:
    for split in ("train", "validate", "test"):
        with _open(CORPUS_URL.format(year=year, split=split)) as response:
            for line in response:
                yield json.loads(line)


def fetch_numeric(out_dir: Path, years: tuple[int, ...]) -> dict:
    """Downloads the FDIC and SEC feeds for every quarter of the given years."""
    out_dir.mkdir(parents=True, exist_ok=True)
    a_rows: list[dict] = []
    b_rows: list[dict] = []
    for year, quarter in [(y, q) for y in years for q in QUARTER_ENDS]:
        query = urllib.parse.urlencode(
            {
                "filters": f"REPDTE:{year}{QUARTER_ENDS[quarter]}",
                "fields": FDIC_FIELDS,
                "limit": 10000,
                "sort_by": "CERT",
                "sort_order": "ASC",
            }
        )
        with _open(f"{FDIC_URL}?{query}") as response:
            payload = json.load(response)
        records = [item["data"] for item in payload["data"]]
        if len(records) != payload["meta"]["total"]:
            raise RuntimeError(f"FDIC sent {len(records)} of {payload['meta']['total']} rows")
        a_rows += fdic_rows(records)
        with _open(SEC_URL.format(year=year, quarter=quarter)) as response:
            b_rows += sec_rows(json.load(response))

    frame_a = pd.DataFrame(a_rows)
    frame_a.to_csv(out_dir / "vendor_a.csv", index=False)
    frame_a.to_parquet(out_dir / "vendor_a.parquet", index=False)
    pd.DataFrame(b_rows).to_json(
        out_dir / "vendor_b.jsonl", orient="records", lines=True, force_ascii=False
    )
    return {"vendor_a_rows": len(a_rows), "vendor_b_rows": len(b_rows)}


def filing_dates(cik: str, years: tuple[int, ...]) -> dict[int, tuple[str, str]]:
    """Looks up (report date, filing date) of the 10-K for each fiscal year.

    The year in EDGAR-CORPUS is the one the report covers. The report itself is
    usually filed in the following year.
    """

    def annual(block: dict) -> Iterator[tuple[str, str]]:
        for form, reported, filed in zip(block["form"], block["reportDate"], block["filingDate"]):
            if form in ("10-K", "10-K405", "10-KT") and reported and int(reported[:4]) in years:
                yield reported, filed

    with _open(SUBMISSIONS_URL.format(name=f"{cik}.json")) as response:
        filings = json.load(response)["filings"]
    first, last = f"{min(years)}-01-01", f"{max(years) + 1}-12-31"
    blocks = [filings["recent"]]
    for page in filings["files"]:
        if page["filingFrom"] <= last and page["filingTo"] >= first:
            time.sleep(0.15)  # the SEC allows ten requests a second
            with _open(SUBMISSIONS_URL.format(name=page["name"])) as response:
                blocks.append(json.load(response))
    found: dict[int, tuple[str, str]] = {}
    for block in blocks:
        for reported, filed in annual(block):
            year = int(reported[:4])
            found[year] = min((reported, filed), found.get(year, (reported, filed)), key=lambda x: x[1])
    time.sleep(0.15)
    return found


def add_dates(rows: list[dict], years: tuple[int, ...]) -> None:
    """Adds ``report_date`` and ``filed_date`` to each row, empty when the SEC lists no 10-K."""
    dates = {cik: filing_dates(cik, years) for cik in sorted({row["cik"] for row in rows})}
    for row in rows:
        row["report_date"], row["filed_date"] = dates[row["cik"]].get(row["fiscal_year"], ("", ""))


def _year_of_text(year: int, ciks: set[str]) -> list[dict]:
    rows = []
    for filing in _corpus(year):
        cik = f"CIK{int(filing['cik']):010d}"
        if cik in ciks:
            rows.append(
                {
                    "cik": cik,
                    "fiscal_year": year,
                    "section": "Item 7. Management's Discussion and Analysis",
                    "body": (filing.get("section_7") or "").strip(),
                }
            )
    return rows


def fetch_text(out_dir: Path, ciks: set[str], years: tuple[int, ...]) -> dict:
    """Keeps the MD&A section of the given registrants, with the day it was filed."""
    with ThreadPoolExecutor(len(years)) as pool:
        rows = [row for part in pool.map(lambda y: _year_of_text(y, ciks), years) for row in part]
    add_dates(rows, years)
    with open(out_dir / "vendor_c.jsonl", "w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"vendor_c_rows": len(rows)}


def stamp(out_dir: Path, counts: dict) -> None:
    """Records when the feeds were downloaded, because both sources revise old quarters."""
    counts = {"downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"), **counts}
    (out_dir / "download.json").write_text(json.dumps(counts, indent=2) + "\n")
