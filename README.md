# VendorTextNormalizer

Joins two numeric feeds and one text feed about the same companies onto one `(entity_id, date)` panel.
It matches companies by name, brings values to one unit, scores the text, and runs quality checks.
The feeds are real: FDIC bank totals, SEC company totals, and 10-K reports.

Runs on a laptop; I measured everything on my M3 MacBook Air.

## Results on real feeds

2019-2020, eight quarters. Files are in `data/out/real/`, 2012-2013 in `data/out/holdout/`.

### Matching FDIC holding companies to SEC filers

| | 2019-2020 | 2012-2013 (not used for tuning) |
|---|---:|---:|
| FDIC entities | 5,156 | 6,854 |
| SEC entities | 7,793 | 9,364 |
| Matched | 432 (8.4%) | 608 (8.9%) |
| Known pairs found | 354 of 378 (93.7%) | 421 of 486 (86.6%) |
| Known pairs matched to another company | 0 | 0 |

The match rate is low because most banks are private and never file with the SEC. The known pairs
measure the matcher instead. They are found without names: same state, and total assets that agree for
at least four quarters. I wrote the abbreviation list after looking at 2019-2020 names, so 2012-2013 is
the fairer number.

### Do the two feeds agree?

| | |
|---|---:|
| Company-quarters with both values | 3,122 |
| Within 1% | 87.5% |
| Within 5% | 94.6% |
| Off by a factor of 1,000 | 3 |

The three are filing errors at the SEC. [FINDINGS.md](FINDINGS.md) lists every defect the feeds had and
what it broke.

### Text

| | |
|---|---:|
| 10-K sections | 765 |
| Scored | 696 |
| Only a pointer to another document, or empty | 69 |
| Median length | 11,628 words |
| Mean sentiment without / with negation | -0.0078 / -0.0077 |

Negation changes the sign of the score in 1 of 696 real reports, against 590 of 1,600 generated ones.

### Loading

89,441 rows take 0.15 s with pandas and 0.08 s with polars (median of five), with identical output.

## Synthetic feed

`gen.py` makes a feed with known defects: name variants, mixed dates, wrong units, duplicates, gaps and
a thousandfold jump near the end. The tests and CI run on it. It matches 183 of 184 known pairs, and the
two checks that should fail on it do.

## What is and is not checked

- Checked: matches against known pairs, pandas against polars, units between the two vendors, report
  dates against the text, and each defect counter on small examples.
- Not checked: matches outside the known pairs, such as brokers and insurers that own a small bank.
  Their names and states agree, but their assets differ too much to confirm the match.
- Not checked: whether the sentiment score means anything. It counts words from a short list.

## How to run

```bash
make setup
make synthetic   # seconds
make real        # about 4 minutes, streams 3.7 GB
make holdout     # half a minute
make test
```

Each step also runs alone: `python -m vtn {gen,bench,resolve,features,report,qc} --feed real`.

## Limitations

- Only total assets are compared, and only for companies that own a bank.
- Names that share no words are never matched (`PNBK SPONSOR LLC` owns Patriot National Bancorp).
- The SEC feed carries the latest filed value, not the one first reported.
- Reports for fiscal 2020 were mostly filed in 2021, after the last quarter in the panel.
- The FDIC and SEC revise old quarters, so a new download can differ slightly.

## What I learned

- TODO
- TODO
- TODO
