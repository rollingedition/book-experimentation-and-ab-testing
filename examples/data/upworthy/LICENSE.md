# Upworthy Research Archive (derived table): licence and attribution

`packages.csv` is derived from the exploratory package set of the Upworthy Research Archive (OSF project `jd64p`).

**Source file:** `upworthy-archive-exploratory-packages-03.12.2020.csv`, 14,260,949 bytes, 22,666 rows, SHA-256 `8368313b060f4015a0c6fb34e6d788163cee29554144aba9390b14922eb9d8ce`, in the OSF folder `upworthy-archive-datasets`.

**Source licence:** Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the OSF project's licence object ("CC-By Attribution 4.0 International"). Full text: https://creativecommons.org/licenses/by/4.0/legalcode

**Attribution:** The Upworthy Research Archive, by Matias, Munger, Aubin Le Quere and Ebersole. Cite the paper: *Scientific Data* 8 (2021), doi 10.1038/s41597-021-00934-7.

**What was changed:**
- Kept five columns only: test ID (`clickability_test_id`), arm index, first-seen date, impressions, clicks.
- Arm index is the position of each package within its test, from 0, ordered by the source file's own row index. The source had no arm index.
- First-seen date is the date part of the package's `created_at`, with the time removed.
- Removed every text column (excerpt, headline, lede, slug, share text), the image ID, the significance, first-place, winner, square and test-week fields, and the update timestamp.
- Sorted rows by test ID, then arm index. Wrote the file as UTF-8 CSV with a header row.
- No values were otherwise altered. Impressions and clicks are as in the source.

**Checks:** every test ID is hexadecimal; no cell outside the test ID contains a letter.

This derived table is not the source file and does not replace it.
