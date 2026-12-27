# Feeds

`python -m vtn gen --feed <name>` writes the raw files to `data/raw/<name>/`. They are not committed.

| File | `real` (2019-2020) and `holdout` (2012-2013) | `synthetic` |
|---|---|---|
| `vendor_a.csv`, `.parquet` | FDIC BankFind: total assets of every insured bank per quarter, in thousands of dollars, with the holding company's name and ID | generated series |
| `vendor_b.jsonl` | SEC XBRL frames: total assets of every company that files with the SEC, in dollars, keyed by CIK | generated series |
| `vendor_c.jsonl` | item 7 of the 10-K reports of the matched companies, from EDGAR-CORPUS on Hugging Face, with filing dates from the SEC (`real` only) | generated text |

None of the sources needs a key. `real` streams about 3.7 GB of 10-K text and keeps 57 MB.

I first planned to use FRED or EIA for vendor A. Their series describe markets and regions, not
companies, so there is nothing to match with SEC filers. The FDIC feed has the same shape and
covers companies that also report to the SEC.
