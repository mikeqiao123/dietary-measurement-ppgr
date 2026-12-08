
from pathlib import Path
import argparse, json, warnings
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

warnings.filterwarnings("ignore", category=FutureWarning)

OUTCOME = "PPGR_primary_raw"

BASELINE = ["Libre_baseline"]
MEAL_TIMING_NUM = ["meal_hour_sin", "meal_hour_cos"]
MEAL_TIMING_CAT = ["meal_type_norm"]
PHENOTYPE_NUM = ["Age", "BMI", "A1c PDL (Lab)"]
PHENOTYPE_CAT = ["Gender"]
LOGGED_NUTRITION = ["Calories", "Carbs", "Protein", "Fat"]

# Predefined scientific block ablations.
# "full" and "minus_nutrition" are not retrained here:
# their exact frozen OOF predictions are reused from Stage1A.
MODEL_SPECS = {
    "full_logged": {
        "num": BASELINE + MEAL_TIMING_NUM + PHENOTYPE_NUM + LOGGED_NUTRITION,
        "cat": MEAL_TIMING_CAT + PHENOTYPE_CAT,
        "source": "frozen_stage1A",
        "stage1A_model": "rf_context_plus_logged",
        "description": "Full context + logged/reference nutrition",
    },
    "minus_nutrition": {
        "num": BASELINE + MEAL_TIMING_NUM + PHENOTYPE_NUM,
        "cat": MEAL_TIMING_CAT + PHENOTYPE_CAT,
        "source": "frozen_stage1A",
        "stage1A_model": "rf_context",
        "description": "Full context, nutrition block removed",
    },
    "minus_baseline_glucose": {
        "num": MEAL_TIMING_NUM + PHENOTYPE_NUM + LOGGED_NUTRITION,
        "cat": MEAL_TIMING_CAT + PHENOTYPE_CAT,
        "source": "new_nested_refit",
        "description": "Baseline glucose removed; all other context + logged/reference nutrition retained",
    },
    "minus_meal_timing_type": {
        "num": BASELINE + PHENOTYPE_NUM + LOGGED_NUTRITION,
        "cat": PHENOTYPE_CAT,
        "source": "new_nested_refit",
        "description": "Meal timing/type block removed; baseline glucose + phenotype + logged/reference nutrition retained",
    },
    "minus_phenotype": {
        "num": BASELINE + MEAL_TIMING_NUM + LOGGED_NUTRITION,
        "cat": MEAL_TIMING_CAT,
        "source": "new_nested_refit",
        "description": "Phenotype block (Age, Gender, BMI, HbA1c) removed; baseline glucose + meal timing/type + logged/reference nutrition retained",
    },
}

def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    slope, intercept = np.polyfit(p, y, 1) if np.std(p) > 0 else (np.nan, np.nan)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": float(mean_absolute_error(y, p)),
        "R2": float(r2_score(y, p)),
        "Pearson_r": float(pearsonr(y, p).statistic)
            if np.std(y) > 0 and np.std(p) > 0 else np.nan,
        "calibration_slope": float(slope),
        "calibration_intercept": float(intercept),
    }

def make_rf(num_cols, cat_cols, seed):
    transformers = []
    if num_cols:
        transformers.append(("num", "passthrough", num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    prep = ColumnTransformer(transformers, remainder="drop")

    pipe = Pipeline([
        ("prep", prep),
        ("model", RandomForestRegressor(
            n_estimators=400,
            random_state=seed,
            n_jobs=-1,
        )),
    ])
    grid = {
        "model__min_samples_leaf": [2, 5, 10],
        "model__max_features": [0.5, 1.0],
    }
    return pipe, grid

def nested_fit_predict(train, test, num_cols, cat_cols, seed):
    Xtr = train[num_cols + cat_cols]
    Xte = test[num_cols + cat_cols]
    ytr = train[OUTCOME].to_numpy(float)
    groups = train["participant"].astype(str).to_numpy()

    pipe, grid = make_rf(num_cols, cat_cols, seed)
    search = GridSearchCV(
        pipe,
        grid,
        scoring="neg_root_mean_squared_error",
        cv=GroupKFold(n_splits=4),
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )
    search.fit(Xtr, ytr, groups=groups)
    return (
        search.predict(Xte),
        search.best_params_,
        float(-search.best_score_),
    )

def participant_bootstrap(wide, n_boot, seed):
    pids = np.array(sorted(wide["participant"].astype(str).unique()))
    idx = {
        pid: wide.index[wide["participant"].astype(str) == pid].to_numpy()
        for pid in pids
    }
    rng = np.random.default_rng(seed)

    rows = []
    ablations = [
        "minus_nutrition",
        "minus_baseline_glucose",
        "minus_meal_timing_type",
        "minus_phenotype",
    ]

    for b in range(n_boot):
        sampled = rng.choice(pids, size=len(pids), replace=True)
        ii = np.concatenate([idx[p] for p in sampled])
        z = wide.loc[ii]
        y = z["observed_PPGR"].to_numpy(float)

        full = metrics(y, z["full_logged"].to_numpy(float))
        rec = {
            "replicate": b,
            "full_RMSE": full["RMSE"],
            "full_MAE": full["MAE"],
            "full_R2": full["R2"],
        }

        for model in ablations:
            mm = metrics(y, z[model].to_numpy(float))
            rec[f"{model}__RMSE"] = mm["RMSE"]
            rec[f"{model}__delta_RMSE_vs_full"] = mm["RMSE"] - full["RMSE"]
            rec[f"{model}__delta_MAE_vs_full"] = mm["MAE"] - full["MAE"]
            rec[f"{model}__delta_R2_vs_full"] = mm["R2"] - full["R2"]
            rec[f"{model}__relative_RMSE_increase_pct"] = (
                (mm["RMSE"] - full["RMSE"]) / full["RMSE"] * 100
                if full["RMSE"] != 0 else np.nan
            )

        rows.append(rec)

    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros"
    )
    ap.add_argument("--seed", type=int, default=20260927)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    root = Path(args.root)

    master_path = root / "CGMacros_Stage0D_Frozen" / "primary_modeling_master.csv"
    folds_path = root / "CGMacros_Stage1A_Logged_Benchmark" / "FROZEN_OUTER_FOLD_ASSIGNMENT.csv"
    stage1a_pred_path = root / "CGMacros_Stage1A_Logged_Benchmark" / "outer_fold_predictions_long.csv"

    for p in [master_path, folds_path, stage1a_pred_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    d = pd.read_csv(master_path, low_memory=False)
    folds = pd.read_csv(folds_path, low_memory=False)
    frozen = pd.read_csv(stage1a_pred_path, low_memory=False)

    # Stable keys
    d["participant"] = d["participant"].astype(str)
    folds["participant"] = folds["participant"].astype(str)
    frozen["participant"] = frozen["participant"].astype(str)

    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce").astype(str)
    folds["timestamp"] = pd.to_datetime(folds["timestamp"], errors="coerce").astype(str)
    frozen["timestamp"] = pd.to_datetime(frozen["timestamp"], errors="coerce").astype(str)

    # Merge only the already-frozen outer-fold assignment.
    d = d.merge(
        folds[["participant", "timestamp", "outer_fold"]],
        on=["participant", "timestamp"],
        how="left",
        validate="one_to_one",
    )

    if len(d) != 1378 or d["participant"].nunique() != 45:
        raise RuntimeError(
            f"Frozen cohort mismatch: n={len(d)}, participants={d['participant'].nunique()}"
        )
    if d["outer_fold"].isna().any():
        raise RuntimeError("Missing frozen outer-fold assignment.")

    # Ensure all predefined features are present and complete.
    all_features = sorted(set(
        BASELINE + MEAL_TIMING_NUM + MEAL_TIMING_CAT +
        PHENOTYPE_NUM + PHENOTYPE_CAT + LOGGED_NUTRITION
    ))
    required = [OUTCOME, "participant", "timestamp", "outer_fold"] + all_features
    missing = [c for c in required if c not in d.columns]
    if missing:
        raise RuntimeError(f"Missing required columns: {missing}")
    if d[required].isna().any().any():
        bad = d[required].isna().sum()
        raise RuntimeError(
            "Unexpected missing values in frozen Stage4A cohort:\n" + str(bad[bad > 0])
        )

    # ----------------------------------------------------------
    # Reuse exact frozen Stage1A OOF predictions for anchors
    # ----------------------------------------------------------
    anchor = frozen[
        frozen["model"].isin(["rf_context", "rf_context_plus_logged"])
    ].copy()

    anchor_wide = anchor.pivot_table(
        index=["participant", "timestamp", "outer_fold", "observed_PPGR"],
        columns="model",
        values="predicted_PPGR",
    ).reset_index().rename(columns={
        "rf_context_plus_logged": "full_logged",
        "rf_context": "minus_nutrition",
    })

    if len(anchor_wide) != 1378:
        raise RuntimeError(
            f"Frozen Stage1A anchor has {len(anchor_wide)} rows; expected 1378."
        )

    # Check the frozen observed outcome matches the current master exactly.
    check = d[
        ["participant", "timestamp", "outer_fold", OUTCOME]
    ].rename(columns={OUTCOME: "master_observed_PPGR"}).merge(
        anchor_wide[
            ["participant", "timestamp", "outer_fold", "observed_PPGR"]
        ],
        on=["participant", "timestamp", "outer_fold"],
        how="inner",
        validate="one_to_one",
    )
    if len(check) != 1378:
        raise RuntimeError("Master and frozen Stage1A anchors do not align one-to-one.")
    max_outcome_diff = float(
        np.max(np.abs(
            check["master_observed_PPGR"].to_numpy(float) -
            check["observed_PPGR"].to_numpy(float)
        ))
    )
    if max_outcome_diff > 1e-8:
        raise RuntimeError(
            f"Frozen Stage1A outcome mismatch: max abs diff={max_outcome_diff}"
        )

    # ----------------------------------------------------------
    # Fit only the three NEW predefined block ablations
    # ----------------------------------------------------------
    pred_rows = []
    hyper_rows = []

    new_specs = [
        "minus_baseline_glucose",
        "minus_meal_timing_type",
        "minus_phenotype",
    ]

    for fold in sorted(d["outer_fold"].astype(int).unique()):
        train = d[d["outer_fold"].astype(int) != fold].copy()
        test = d[d["outer_fold"].astype(int) == fold].copy()

        train_part = set(train["participant"])
        test_part = set(test["participant"])
        if train_part & test_part:
            raise RuntimeError(f"Participant leakage detected in outer fold {fold}")

        print(
            f"\nOUTER FOLD {fold}: train={len(train)}, test={len(test)}, "
            f"train participants={len(train_part)}, test participants={len(test_part)}"
        )

        for spec_name in new_specs:
            spec = MODEL_SPECS[spec_name]
            pred, best, inner_rmse = nested_fit_predict(
                train,
                test,
                spec["num"],
                spec["cat"],
                args.seed + int(fold),
            )

            hyper_rows.append({
                "outer_fold": int(fold),
                "model": spec_name,
                "description": spec["description"],
                "inner_best_RMSE": inner_rmse,
                "best_params_json": json.dumps(best, sort_keys=True),
                "numeric_features_json": json.dumps(spec["num"]),
                "categorical_features_json": json.dumps(spec["cat"]),
            })

            for j, (_, r) in enumerate(test.iterrows()):
                pred_rows.append({
                    "participant": r["participant"],
                    "timestamp": r["timestamp"],
                    "outer_fold": int(fold),
                    "model": spec_name,
                    "observed_PPGR": float(r[OUTCOME]),
                    "predicted_PPGR": float(pred[j]),
                })

    new_preds = pd.DataFrame(pred_rows)

    # One paired row per meal
    new_wide = new_preds.pivot_table(
        index=["participant", "timestamp", "outer_fold", "observed_PPGR"],
        columns="model",
        values="predicted_PPGR",
    ).reset_index()

    wide = anchor_wide.merge(
        new_wide,
        on=["participant", "timestamp", "outer_fold", "observed_PPGR"],
        how="inner",
        validate="one_to_one",
    )

    if len(wide) != 1378:
        raise RuntimeError(f"Paired ablation rows={len(wide)}; expected 1378.")

    # ----------------------------------------------------------
    # Point estimates
    # ----------------------------------------------------------
    model_order = [
        "full_logged",
        "minus_nutrition",
        "minus_baseline_glucose",
        "minus_meal_timing_type",
        "minus_phenotype",
    ]

    y = wide["observed_PPGR"].to_numpy(float)
    point = {}
    for model in model_order:
        mm = metrics(y, wide[model].to_numpy(float))
        point[model] = {
            "description": MODEL_SPECS[model]["description"],
            "source": MODEL_SPECS[model]["source"],
            **mm,
        }

    full_rmse = point["full_logged"]["RMSE"]
    full_mae = point["full_logged"]["MAE"]
    full_r2 = point["full_logged"]["R2"]

    # ----------------------------------------------------------
    # Participant-cluster bootstrap over paired frozen OOF errors
    # ----------------------------------------------------------
    boot = participant_bootstrap(wide, args.n_boot, args.seed)

    contrasts = {}
    for model in model_order[1:]:
        delta_rmse = point[model]["RMSE"] - full_rmse
        delta_mae = point[model]["MAE"] - full_mae
        delta_r2 = point[model]["R2"] - full_r2

        contrasts[model] = {
            "description": MODEL_SPECS[model]["description"],
            "delta_RMSE_ablated_minus_full": delta_rmse,
            "delta_RMSE_95CI": [
                float(boot[f"{model}__delta_RMSE_vs_full"].quantile(.025)),
                float(boot[f"{model}__delta_RMSE_vs_full"].quantile(.975)),
            ],
            "delta_MAE_ablated_minus_full": delta_mae,
            "delta_MAE_95CI": [
                float(boot[f"{model}__delta_MAE_vs_full"].quantile(.025)),
                float(boot[f"{model}__delta_MAE_vs_full"].quantile(.975)),
            ],
            "delta_R2_ablated_minus_full": delta_r2,
            "relative_RMSE_increase_pct": (
                delta_rmse / full_rmse * 100 if full_rmse != 0 else np.nan
            ),
            "relative_RMSE_increase_pct_95CI": [
                float(boot[f"{model}__relative_RMSE_increase_pct"].quantile(.025)),
                float(boot[f"{model}__relative_RMSE_increase_pct"].quantile(.975)),
            ],
        }

    # ----------------------------------------------------------
    # Output
    # ----------------------------------------------------------
    outdir = root / "CGMacros_Stage4A_Block_Ablation"
    outdir.mkdir(parents=True, exist_ok=True)

    new_preds.to_csv(
        outdir / "new_ablation_OOF_predictions_long.csv",
        index=False,
    )
    pd.DataFrame(hyper_rows).to_csv(
        outdir / "new_ablation_inner_cv_hyperparameters.csv",
        index=False,
    )
    wide.to_csv(
        outdir / "paired_block_ablation_OOF_predictions_1378.csv",
        index=False,
    )
    boot.to_csv(
        outdir / "participant_cluster_bootstrap_draws.csv",
        index=False,
    )

    result = {
        "n_meals": 1378,
        "n_participants": 45,
        "status": "PREDEFINED_SCIENTIFIC_ABLATION",
        "outcome": "raw Libre positive iAUC0-120",
        "model_family": "Random forest",
        "outer_validation": "exact frozen Stage1A 5-fold participant-level outer folds",
        "inner_tuning": "4-fold GroupKFold by participant within each outer-training set",
        "hyperparameter_grid": {
            "n_estimators": 400,
            "min_samples_leaf": [2, 5, 10],
            "max_features": [0.5, 1.0],
        },
        "anchor_rule": (
            "Exact frozen Stage1A OOF predictions are reused for the full logged/reference "
            "model and the minus-nutrition/context-only model; only the three new predefined "
            "block ablations are refit."
        ),
        "bootstrap": (
            "5000 participant-cluster bootstrap replicates over paired OOF predictions; "
            "models are not refit within bootstrap replicates."
        ),
        "interpretation_rule": (
            "Delta RMSE is predictive information loss conditional on the remaining feature "
            "blocks after retuning the same RF family. Block effects are not causal and are "
            "not additive because information can be correlated/redundant across blocks."
        ),
        "models": point,
        "contrasts_vs_full": contrasts,
    }

    (outdir / "stage4A_block_ablation_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    compact = {
        "full_logged_RMSE": point["full_logged"]["RMSE"],
        "ablations": {
            model: {
                "RMSE": point[model]["RMSE"],
                "delta_RMSE_vs_full": contrasts[model]["delta_RMSE_ablated_minus_full"],
                "delta_RMSE_95CI": contrasts[model]["delta_RMSE_95CI"],
                "relative_RMSE_increase_pct": contrasts[model]["relative_RMSE_increase_pct"],
            }
            for model in model_order[1:]
        }
    }

    print("\n================ STAGE 4A BLOCK ABLATION ================")
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    print("\nWrote:", outdir)

if __name__ == "__main__":
    main()
