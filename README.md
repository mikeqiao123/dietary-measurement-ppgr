# Dietary measurement and PPGR predictive utility

Public repository: https://github.com/mikeqiao123/dietary-measurement-ppgr

Code accompanying **Nutritional accuracy and predictive utility of image-based dietary assessment for postprandial glucose prediction**. This public release contains analysis code, environment and protocol documentation, and cohort-level prediction summaries. The updated V7 manuscript, supplementary v3, figure/source tables and author data remain in the separate author package. Granular figure-source data and related figures/manuscript files were held from this upload after automatic review identified possible sensitive health-data inference. No blocked payload is published through an alternative representation.

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/verify_repository.py
python scripts/aggregate_report.py
```

The public commands verify release hashes/source syntax and three aggregate arithmetic checks, and create a cohort-level summary plot. They do not train models.

## Recalculate saved predictions with authorized author data

```bash
python scripts/reproduce_saved.py --author-data /path/to/PPGR_author_reproducibility_bundle/data
```

26 saved-prediction checks passed in packaging. Individual-level health records, inferred identity linkage, original photos and third-party weights are not in this repository. Obtain source data under their original terms; see docs/DATA_ACCESS.md. No new data-redistribution permission is created by publishing code.

## Model runs

Use a new work directory. Commands below require the authorized companion author bundle.

```bash
python scripts/run_analysis.py primary-check --author-bundle /path/to/PPGR_author_reproducibility_bundle --work work/ac400_check
python scripts/run_analysis.py primary-full --author-bundle /path/to/PPGR_author_reproducibility_bundle --work work/ac400_full
python scripts/run_analysis.py equal-mae --author-bundle /path/to/PPGR_author_reproducibility_bundle --work work/equal_mae
python scripts/run_analysis.py cross-cohort --author-bundle /path/to/PPGR_author_reproducibility_bundle --work work/cross_cohort --jobs 1
```

**The strict primary baseline gate failed in the integration Linux environment.** No primary Monte Carlo was run. Archived original Windows package versions are recorded separately. Do not replace official estimates with the Linux refit or relax the 1e-8 gate. Full equal-MAE/transfer fitting was not rerun during packaging. Main figures were regenerated privately, but the plotting assets are withheld from this public upload. See docs/VERIFICATION.md and docs/REPRODUCIBILITY.md for exact scope.

## Contents

- src/: original image, cohort, calibration and discrepancy-analysis code.
- scripts/: safe staging entry points, retained-prediction recalculation, public aggregate report and integrity check.
- data/aggregate/: cohort-level primary prediction and CGMacros propagation summaries only.
- provenance/: run records, environment, training-selection JSON and file hashes.
- docs/: reproduction limits, source data access and publication notes.

The source data are not intake gold standards; Shanghai linkage remains inferred. Code-only reproduction capabilities and empirical claims are distinguished throughout. This repository is a release candidate, not a claim of complete end-to-end exact replication. No blanket open-source licence is asserted until the rights holders select one.
