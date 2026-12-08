# Reproduction scope

| Component | Available material | Packaging validation | Remaining limit |
|---|---|---|---|
| Nutrition5k selection/refit | Original source; selected model and final run JSON | Both report ResNet50, 9 epochs; final run seed 20260924, CPU | Actual historical batch/warm-up command not recovered; defaults 16/3 are not asserted as observed settings; weights/photos absent |
| CGMacros primary and adaptations | Input tables, saved OOF and original code | Saved RMSEs recalculated; frozen folds checked | Linux primary refit failed strict 1e-8 per-prediction gate; full propagation not rerun |
| RF400 discrepancy propagation | Hash-matched runner, original model and sampling code; retained aggregate results | Original source hashes checked | Whole 88.2 MB frozen ZIP unavailable as bytes in this session; full frozen MC arrays not recovered; no fabricated replacement arrays |
| CalorieK | Newly recovered StageX scripts, manifest, predictions in companion bundle | Inference specification archived | Exact checkpoint/processor bytes and full historical downstream runner not restored |
| Shanghai within-cohort | Stage2–5 code, derived inputs, saved predictions in companion | Saved within-cohort RMSE recalculated | Original source data/clinical workbook and independently confirmed identity linkage not bundled publicly |
| Equal-MAE sign analysis | Stage7 runner and complete saved draw/error tables | Equal errors across sign conditions and RMSE checked | Uses historical refit baseline; never merged with official primary predictor |
| Cohort transfer | Stage8 runner, saved outputs, source metadata; archived models in source ZIP | 16 all-target RF/Ridge RMSEs recalculated | Full fitting not rerun in this packaging step; no new independent confirmation |
| Main figures | Original v4 code and input archives in companion | Figure generation command completed | Some display values are fixed constants inherited from original plot script; all figures are not regenerated exclusively from fitted models |

`requirements.txt` pins the tested integration environment (Python 3.12). `requirements-historical-ac400.txt` is a transcription of the archived Windows Python 3.11.16 environment, not an installation claim or proof of portability. Exact archived versions may require separate environment restoration. Image-runtime dependencies are listed separately without invented historical pins.

Original scripts are retained with their historical assumptions, including some local paths and raw-workbook dependencies. The supported entry points are the top-level scripts documented in README. Reproduction from newly downloaded raw images/CGM through every published table is not currently turnkey.

The strict runner and three original RF/resampling Python sources were recovered byte-for-byte against the frozen run hashes. The recovered master/image/parameter tables and fold assignment were matched where possible. The older handoff OOF file is retained separately; its file hash differs from the frozen-run input fingerprint despite sharing the same schema and retained rounded metrics. Do not describe the recovered input bundle as byte-identical to the whole frozen release.


## Online publication subset

The table above describes the author package. In the online repository, granular figure-source tables, figures, manuscript files, supplementary table exports and the corresponding plotting source are withheld after automatic review. Only overall-cohort primary prediction and CGMacros propagation summary CSVs are public. This is a content-scope restriction, not a new numerical finding.
