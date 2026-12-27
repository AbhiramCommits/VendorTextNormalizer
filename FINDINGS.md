# What the real feeds broke

Counts are for 2019-2020 and come from `data/out/real/` unless noted.

## Names

| Found in the feeds | Count | What went wrong | Fix |
|---|---:|---|---|
| FDIC abbreviates names (`BCORP`, `FINL`, `CMTY`) | most holding companies | exact matching missed about half of the known pairs | abbreviations are written out |
| SEC names with a non-breaking space | 1,940 rows | the same company looked like two names | punctuation and spaces are normalized |
| SEC names with a state suffix (`/PA/`, `INC/RI`) | 788 rows | the suffix became part of the name | suffix is dropped |
| FDIC companies that appear under several names | 49 | each name was matched on its own, so one company counted twice | names are grouped by ID first |
| SEC companies that appear under several names | 2,576 | nothing | all names are compared |
| Same name, different company or parent | 11 left open | one candidate was picked without a warning | state must agree, and ties stay `ambiguous` |

## Numbers

| Found in the feeds | Count | What went wrong | Fix |
|---|---:|---|---|
| One holding company owns several banks | 1,766 holding-quarters, up to 16 banks | banks were averaged | banks are added up |
| SEC totals filed in thousands instead of dollars | 3 | nothing noticed, because the unit check always passed | the check now compares both vendors |
| Quarter not ending on a calendar quarter | 6,748 SEC rows | 16 rows of matched companies get no FDIC value | kept |
| Total assets of zero | 474 SEC rows | none, they match no bank | kept |

The three unit errors are Great Southern Bancorp (2020-09-30) and Southern Missouri Bancorp
(2019-03-31 and 2020-03-31). Both filed values a thousand times too small in those quarters and
correct ones in the others.

Some gaps are not errors. The FDIC adds up banks, the SEC consolidates the whole company:

- Brokers and insurers that own a bank are larger at the SEC. Ameriprise is 26 times larger.
- Capital One and Greene County Bancorp are smaller at the SEC. Each has two banks. The likely
  reason is that money between the two counts twice in the FDIC sum; I did not trace it.

## Text

| Found in the feeds | Count | What went wrong | Fix |
|---|---:|---|---|
| Reports are filed weeks after the quarter ends | 765 | text was joined on equal dates, which fits 2 panel rows | each row gets the latest report filed by then |
| The dataset's year is the fiscal year, not the filing year | 765 | text would have reached quarters before it was published | dates come from the SEC, matched by report date |
| Item 7 only points to the annual report | 63 | a pointer was scored like a report | sections under 250 words are not scored |
| Item 7 is empty | 6 | same | not scored |

The report date appears in the text of 691 of the 696 scored reports.

Two faults had nothing to do with the feeds but showed up on real text: the negation rule never saw
commas, so "did not close, growth continued" counted as negative, and "didn't" was not a negation.
