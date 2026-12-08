# Integration verification — 2026-12-08

Executed in Linux, Python 3.12, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0, joblib 1.5.3 and matplotlib 3.10.8.

| Check | Result |
|---|---|
| Recompute retained prediction metrics / invariants | 26 passed, 0 failed |
| Public aggregate arithmetic | 3 passed |
| Main-figure generation | Completed for Figure 1–4 and agreement figure |
| Regenerated figure numerical source table | All 2020 retained rows matched, atol 1e-10 / rtol 1e-12 |
| RF400 original baseline refit gate | **FAILED**, tolerance 1e-8; no primary Monte Carlo was run |
| Full refit of equal-MAE / transfer analyses | Not run during packaging |
| New GitHub remote publication | Not performed; no accessible installation/repository |

## Failed strict gate details

| Condition | Current Linux RMSE | Official RMSE | Max absolute per-meal difference | Number above tolerance |
|---|---:|---:|---:|---:|
| Logged | 2388.088896312065 | 2389.2443822698187 | 228.01436934523917 | 1332 |
| Image retrained | 2540.9531221727425 | 2541.189769959994 | 52.71225554098692 | 1164 |

This was a portability check, not a new manuscript analysis. The difference is recorded without assigning a single proven cause. The historical Windows environment is archived separately. The failure was preserved and no seed search, relaxed tolerance, substituted predictions or silent baseline replacement was used.

Machine-readable run records are in `provenance/integration_verification/`; individual predictions from this failed check remain in the private author bundle. Source syntax validation does not execute legacy scripts or load third-party pickle/joblib files.
