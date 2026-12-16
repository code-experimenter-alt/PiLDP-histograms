# Data sources

Both ZIP files are unmodified downloads from the UCI Machine Learning
Repository under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The original UCI documentation and attribution are included in the archives.

* Barry Becker and Ronny Kohavi (1996), [Adult](https://doi.org/10.24432/C5XW20).
  [Download](https://archive.ics.uci.edu/static/public/2/adult.zip).
  Combine both splits in source order. Strip the trailing period on test
  labels and cross 16 education codes with two income bands. All 48,842 rows
  are used. The 512-cell view also includes occupation in lexicographic
  order, including the question-mark category.
* Marko Bohanec (1988), [Car Evaluation](https://doi.org/10.24432/C5JP48).
  [Download](https://archive.ics.uci.edu/static/public/19/car+evaluation.zip).
  The last column of the constructed decision table gives four categories
  for 1,728 rows.
* Zipf is synthetic. NumPy generates 30,000 values in 128 categories with
  exponent 1.15 and seed 202614. The tail study varies the exponent.

All privacy tiers are simulated choices. No subject's actual preference
is observed. The input checker reconstructs the two Adult views, Car and
Zipf from these sources and compares every assignment with its saved array.
Run sha256sum -c data/SHA256SUMS from the repository root to confirm the
original download digests.
