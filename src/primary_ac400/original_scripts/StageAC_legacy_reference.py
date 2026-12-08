#!/usr/bin/env python3
# Stage AC: Cross-fitted empirical observed-discrepancy resampling in full-context PPGR models.
# Requirements: numpy, pandas, scikit-learn.
# Run from this directory: python StageAC_empirical_residual_full_context.py

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
INP = ROOT / "inputs"
N_REPS = 20
K_NEIGHBORS = 20
N_TREES = 300
SEED_BASE = 20261112
BOOT_B = 2000
PAIR_BOOT_B = 3000

NUTS = ["Calories", "Carbs", "Protein", "Fat"]
NUM_CONTEXT = ["Libre_baseline", "Age", "BMI", "A1c PDL (Lab)", "meal_hour_sin", "meal_hour_cos"]
CAT_CONTEXT = ["meal_type_norm", "Gender"]
SOURCES = {
    "ResNet50": ["image_pred_Calories", "image_pred_Carbs", "image_pred_Protein", "image_pred_Fat"],
    "CalorieK": ["pred_kcal", "pred_carb_g", "pred_protein_g", "pred_fat_g"],
}
YCOL = "PPGR_primary_raw"
GROUP = "participant"

def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))

def get_params(hp, fold, model_name):
    row = hp[(hp.outer_fold == fold) & (hp.model == model_name)]
    if len(row) != 1:
        raise ValueError(f"Expected one hyperparameter row: fold={fold}, model={model_name}")
    return json.loads(row.iloc[0].best_params_json)

def make_model(params, seed=42):
    pre = ColumnTransformer([
        ("numeric", "passthrough", NUM_CONTEXT + NUTS),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CAT_CONTEXT),
    ], remainder="drop")
    rf = __import__("sklearn.ensemble", fromlist=["RandomForestRegressor"]).RandomForestRegressor(
        n_estimators=N_TREES,
        max_features=params["model__max_features"],
        min_samples_leaf=params["model__min_samples_leaf"],
        random_state=seed,
        n_jobs=1,
    )
    return Pipeline([("preprocessor", pre), ("model", rf)])

def make_X(df, macro_values):
    x = df[NUM_CONTEXT + CAT_CONTEXT].copy()
    for j, c in enumerate(NUTS):
        x[c] = macro_values[:, j]
    return x[NUM_CONTEXT + CAT_CONTEXT + NUTS]

def make_X_actual(df, pred_cols):
    x = df[NUM_CONTEXT + CAT_CONTEXT].copy()
    for j, c in enumerate(NUTS):
        x[c] = df[pred_cols[j]].to_numpy(float)
    return x[NUM_CONTEXT + CAT_CONTEXT + NUTS]

def build_pools(df, target_idx, donor_idx, exclude_same_group, k):
    target_macro = df.iloc[target_idx][NUTS].to_numpy(float)
    donor_macro = df.iloc[donor_idx][NUTS].to_numpy(float)
    mu = donor_macro.mean(axis=0)
    sd = donor_macro.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    tz = (target_macro - mu) / sd
    dz = (donor_macro - mu) / sd
    same = None
    if exclude_same_group:
        same = (df.iloc[target_idx][GROUP].astype(str).to_numpy()[:, None] ==
                df.iloc[donor_idx][GROUP].astype(str).to_numpy()[None, :])
    dist = np.sum((tz[:, None, :] - dz[None, :, :]) ** 2, axis=2)
    if same is not None:
        dist[same] = np.inf
    kk = min(k, dist.shape[1] - (1 if exclude_same_group else 0))
    joint = np.argpartition(dist, kth=kk - 1, axis=1)[:, :kk]
    marginal = []
    for j in range(len(NUTS)):
        dj = np.abs(tz[:, j, None] - dz[None, :, j])
        if same is not None:
            dj[same] = np.inf
        marginal.append(np.argpartition(dj, kth=kk - 1, axis=1)[:, :kk])
    return {"joint": joint, "marginal": np.stack(marginal), "exclude_same_group": exclude_same_group}

def draw_residuals(df, target_idx, donor_idx, donor_resid, pools, mode, rng):
    nt, nd = len(target_idx), len(donor_idx)
    if mode in ("conditional_joint", "centered_conditional_joint"):
        pool = pools["joint"]
        chosen = pool[np.arange(nt), rng.integers(0, pool.shape[1], size=nt)]
        out = donor_resid[chosen].copy()
        if mode == "centered_conditional_joint":
            out -= donor_resid.mean(axis=0, keepdims=True)
        return out
    if mode == "conditional_marginal_independent":
        out = np.zeros((nt, donor_resid.shape[1]), float)
        mp = pools["marginal"]
        for j in range(donor_resid.shape[1]):
            chosen = mp[j, np.arange(nt), rng.integers(0, mp.shape[2], size=nt)]
            out[:, j] = donor_resid[chosen, j]
        return out
    if mode == "unconditional_joint":
        out = np.empty((nt, donor_resid.shape[1]), float)
        donor_groups = df.iloc[donor_idx][GROUP].astype(str).to_numpy()
        target_groups = df.iloc[target_idx][GROUP].astype(str).to_numpy()
        if pools["exclude_same_group"]:
            for i, group in enumerate(target_groups):
                eligible = np.flatnonzero(donor_groups != group)
                out[i] = donor_resid[rng.choice(eligible)]
        else:
            out = donor_resid[rng.integers(0, nd, size=nt)].copy()
        return out
    raise ValueError(mode)

def participant_bootstrap_delta(y, pred_base, mse_condition_by_row, groups, B, seed):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in unique}
    base_sq = (y - pred_base) ** 2
    vals = np.empty(B)
    for b in range(B):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([rows[g] for g in sampled])
        vals[b] = np.sqrt(np.mean(mse_condition_by_row[idx])) - np.sqrt(np.mean(base_sq[idx]))
    return vals

def paired_cluster_bootstrap(mse_a, mse_b, groups, B, seed):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in unique}
    vals = np.empty(B)
    for b in range(B):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([rows[g] for g in sampled])
        vals[b] = np.sqrt(np.mean(mse_a[idx])) - np.sqrt(np.mean(mse_b[idx]))
    return vals

def icc1_approx(y, groups):
    tmp = pd.DataFrame({"y": np.asarray(y), "g": np.asarray(groups)}).dropna()
    grouped = tmp.groupby("g")["y"]
    ni = grouped.size().values
    means = grouped.mean().values
    grand = tmp.y.mean()
    N, k = len(tmp), len(ni)
    ssb = np.sum(ni * (means - grand) ** 2)
    ssw = sum(np.sum((x.y - x.y.mean()) ** 2) for _, x in tmp.groupby("g"))
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - np.sum(ni ** 2) / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))

def main():
    df = pd.read_csv(INP / "CGMacros_primary_modeling_master.csv")
    pred = pd.read_csv(INP / "AB_image_nutrition_predictions.csv")
    logged_hp = pd.read_csv(INP / "stage1a_logged_inner_hyperparameters.csv")
    image_hp = pd.read_csv(INP / "stage1c_image_inner_hyperparameters.csv")
    official_oof = pd.read_csv(INP / "stage1c_original_oof_predictions.csv")
    df = df.merge(pred, on="row_id", how="left", validate="one_to_one")
    assert len(df) == 1378 and df[["outer_fold"] + sum(SOURCES.values(), [])].notna().all().all()
    df = df.sort_values("row_id").reset_index(drop=True)
    y = df[YCOL].to_numpy(float)
    groups = df[GROUP].astype(str).to_numpy()
    folds = sorted(df.outer_fold.astype(int).unique())
    for f in folds:
        tr = np.flatnonzero(df.outer_fold.to_numpy() != f)
        te = np.flatnonzero(df.outer_fold.to_numpy() == f)
        assert set(groups[tr]).isdisjoint(set(groups[te]))

    # Observed discrepancies are computed against logged nutrition, not weighed truth.
    for source, cols in SOURCES.items():
        for j, nut in enumerate(NUTS):
            df[f"resid_{source}_{nut}"] = df[cols[j]] - df[nut]

    pred_store = {"logged_baseline": np.full(len(df), np.nan)}
    rep_store = {}
    modes = ["conditional_joint", "unconditional_joint",
             "conditional_marginal_independent", "centered_conditional_joint"]
    for source in SOURCES:
        pred_store[f"{source}_actual_frozen"] = np.full(len(df), np.nan)
        pred_store[f"{source}_actual_retrained"] = np.full(len(df), np.nan)
        for mode in modes:
            rep_store[f"{source}_{mode}_frozen"] = np.full((N_REPS, len(df)), np.nan)
        rep_store[f"{source}_conditional_joint_retrained"] = np.full((N_REPS, len(df)), np.nan)

    fold_audit = []
    generated_test = {s: np.full((N_REPS, len(df), 4), np.nan) for s in SOURCES}
    for fold in folds:
        tr = np.flatnonzero(df.outer_fold.to_numpy() != fold)
        te = np.flatnonzero(df.outer_fold.to_numpy() == fold)
        hp_log = get_params(logged_hp, int(fold), "rf_context_plus_logged")
        logged_model = make_model(hp_log, seed=42)
        Xtr_log = make_X(df.iloc[tr], df.iloc[tr][NUTS].to_numpy(float))
        Xte_log = make_X(df.iloc[te], df.iloc[te][NUTS].to_numpy(float))
        logged_model.fit(Xtr_log, y[tr])
        pred_store["logged_baseline"][te] = logged_model.predict(Xte_log)
        audit = {"fold": int(fold), "n_train": len(tr), "n_test": len(te),
                 "n_train_participants": len(set(groups[tr])),
                 "n_test_participants": len(set(groups[te]))}

        train_pools = build_pools(df, tr, tr, True, K_NEIGHBORS)
        test_pools = build_pools(df, te, tr, False, K_NEIGHBORS)
        for source, pred_cols in SOURCES.items():
            hp_img = get_params(image_hp, int(fold), "rf_context_plus_image")
            Xtr_img = make_X_actual(df.iloc[tr], pred_cols)
            Xte_img = make_X_actual(df.iloc[te], pred_cols)
            pred_store[f"{source}_actual_frozen"][te] = logged_model.predict(Xte_img)
            image_model = make_model(hp_img, seed=42)
            image_model.fit(Xtr_img, y[tr])
            pred_store[f"{source}_actual_retrained"][te] = image_model.predict(Xte_img)

            residual_cols = [f"resid_{source}_{nut}" for nut in NUTS]
            donor_resid = df.iloc[tr][residual_cols].to_numpy(float)
            for rep in range(N_REPS):
                rng = np.random.default_rng(SEED_BASE + int(fold) * 100000 + rep * 100 +
                                            (0 if source == "ResNet50" else 50))
                train_e = draw_residuals(df, tr, tr, donor_resid, train_pools, "conditional_joint", rng)
                test_e = draw_residuals(df, te, tr, donor_resid, test_pools, "conditional_joint", rng)
                generated_test[source][rep, te, :] = test_e
                train_mac = df.iloc[tr][NUTS].to_numpy(float) + train_e
                test_mac = df.iloc[te][NUTS].to_numpy(float) + test_e
                Xte_emp = make_X(df.iloc[te], test_mac)
                rep_store[f"{source}_conditional_joint_frozen"][rep, te] = logged_model.predict(Xte_emp)
                retrained_model = make_model(hp_img, seed=SEED_BASE + rep * 100 + int(fold))
                retrained_model.fit(make_X(df.iloc[tr], train_mac), y[tr])
                rep_store[f"{source}_conditional_joint_retrained"][rep, te] = retrained_model.predict(Xte_emp)

                for mode in ["unconditional_joint", "conditional_marginal_independent",
                             "centered_conditional_joint"]:
                    test_e_ab = draw_residuals(df, te, tr, donor_resid, test_pools, mode, rng)
                    test_mac_ab = df.iloc[te][NUTS].to_numpy(float) + test_e_ab
                    rep_store[f"{source}_{mode}_frozen"][rep, te] = logged_model.predict(
                        make_X(df.iloc[te], test_mac_ab)
                    )
            audit[f"{source}_image_hyperparameters"] = json.dumps(hp_img)
        fold_audit.append(audit)
        print(f"Completed outer fold {fold}")

    base_pred = pred_store["logged_baseline"]
    base_rmse = rmse(y, base_pred)
    metric_rows = []
    mse_map = {"logged_baseline": (y - base_pred) ** 2}

    def add_single(name, pred, source_type):
        mse = (y - pred) ** 2
        boot = participant_bootstrap_delta(y, base_pred, mse, groups, BOOT_B, 20261112 + len(metric_rows))
        metric_rows.append({
            "condition": name, "source_type": source_type,
            "RMSE": rmse(y, pred), "delta_RMSE_vs_logged": rmse(y, pred) - base_rmse,
            "cluster_bootstrap_CI_low": np.quantile(boot, .025),
            "cluster_bootstrap_CI_high": np.quantile(boot, .975),
        })
        mse_map[name] = mse

    for source in SOURCES:
        for cond in ["actual_frozen", "actual_retrained"]:
            add_single(f"{source}_{cond}", pred_store[f"{source}_{cond}"], "actual image prediction")
    for key, arr in rep_store.items():
        mse = np.mean((arr - y[None, :]) ** 2, axis=0)
        boot = participant_bootstrap_delta(y, base_pred, mse, groups, BOOT_B, 20261112 + len(metric_rows))
        rep_rmse = np.sqrt(np.mean((arr - y[None, :]) ** 2, axis=1))
        metric_rows.append({
            "condition": key, "source_type": "empirical residual resampling",
            "RMSE": np.sqrt(np.mean(mse)), "delta_RMSE_vs_logged": np.sqrt(np.mean(mse)) - base_rmse,
            "cluster_bootstrap_CI_low": np.quantile(boot, .025),
            "cluster_bootstrap_CI_high": np.quantile(boot, .975),
            "replicate_RMSE_mean": rep_rmse.mean(), "replicate_RMSE_sd": rep_rmse.std(ddof=1),
            "replicate_RMSE_q025": np.quantile(rep_rmse, .025), "replicate_RMSE_q975": np.quantile(rep_rmse, .975),
        })
        mse_map[key] = mse

    # Official source OOF benchmark and reconstruction audit.
    official = official_oof.merge(df[["participant", "timestamp", "row_id"]], on=["participant", "timestamp"],
                                  how="left", validate="one_to_one")
    official = official.sort_values("row_id")
    official_logged = rmse(official.observed_PPGR, official.rf_context_plus_logged)
    official_image = rmse(official.observed_PPGR, official.rf_context_plus_image)
    audit_df = pd.DataFrame([
        {"model": "full context + logged nutrition", "official_source_OOF_RMSE": official_logged,
         "AC_reconstructed_RMSE": base_rmse, "difference": base_rmse - official_logged},
        {"model": "full context + ResNet50 nutrition", "official_source_OOF_RMSE": official_image,
         "AC_reconstructed_RMSE": rmse(y, pred_store["ResNet50_actual_retrained"]),
         "difference": rmse(y, pred_store["ResNet50_actual_retrained"]) - official_image},
    ])

    # Pairwise participant-cluster bootstrap contrasts.
    pairs = [
        ("ResNet50_conditional_joint_frozen", "ResNet50_actual_frozen"),
        ("ResNet50_conditional_joint_retrained", "ResNet50_actual_retrained"),
        ("ResNet50_conditional_joint_frozen", "ResNet50_unconditional_joint_frozen"),
        ("ResNet50_conditional_joint_frozen", "ResNet50_centered_conditional_joint_frozen"),
        ("ResNet50_conditional_joint_frozen", "ResNet50_conditional_marginal_independent_frozen"),
        ("CalorieK_conditional_joint_frozen", "CalorieK_actual_frozen"),
        ("CalorieK_conditional_joint_retrained", "CalorieK_actual_retrained"),
        ("CalorieK_conditional_joint_frozen", "CalorieK_unconditional_joint_frozen"),
    ]
    pair_rows = []
    for i, (a, b) in enumerate(pairs):
        boot = paired_cluster_bootstrap(mse_map[a], mse_map[b], groups, PAIR_BOOT_B, 9000 + i)
        pair_rows.append({"condition_A": a, "condition_B": b,
                          "delta_RMSE_A_minus_B": np.sqrt(np.mean(mse_map[a])) - np.sqrt(np.mean(mse_map[b])),
                          "CI_low": np.quantile(boot, .025), "CI_high": np.quantile(boot, .975)})

    # Residual sampler fidelity on held-out participants.
    fidelity_rows, corr_rows, icc_rows = [], [], []
    for source in SOURCES:
        actual = np.column_stack([df[f"resid_{source}_{nut}"].to_numpy(float) for nut in NUTS])
        gen = generated_test[source].reshape(-1, 4)
        for j, nut in enumerate(NUTS):
            fidelity_rows.append({
                "model": source, "nutrient": nut,
                "actual_heldout_mean": actual[:, j].mean(), "generated_mean": gen[:, j].mean(),
                "actual_heldout_SD": actual[:, j].std(ddof=1), "generated_SD": gen[:, j].std(ddof=1),
                "actual_spearman_residual_vs_logged": pd.Series(actual[:, j]).corr(pd.Series(df[nut]), method="spearman"),
                "generated_spearman_residual_vs_logged": pd.Series(gen[:, j]).corr(
                    pd.Series(np.tile(df[nut].to_numpy(float), N_REPS)), method="spearman"),
            })
            icc_rows.append({"model": source, "nutrient": nut,
                             "participant_residual_ICC1_approx": icc1_approx(df[f"resid_{source}_{nut}"], groups)})
        ca, cg = np.corrcoef(actual.T), np.corrcoef(gen.T)
        for i, n1 in enumerate(NUTS):
            for j, n2 in enumerate(NUTS):
                if j > i:
                    corr_rows.append({"model": source, "nutrient_pair": f"{n1}-{n2}",
                                      "actual_heldout_corr": ca[i, j], "generated_corr": cg[i, j]})

    # k-neighbour sensitivity (ResNet50, frozen full-context model).
    k_rows = []
    for k in [10, 20, 50]:
        # k=20 is the primary residual prediction already generated.
        if k == K_NEIGHBORS:
            arr = rep_store["ResNet50_conditional_joint_frozen"]
        else:
            arr = np.full((N_REPS, len(df)), np.nan)
            for fold in folds:
                tr = np.flatnonzero(df.outer_fold.to_numpy() != fold)
                te = np.flatnonzero(df.outer_fold.to_numpy() == fold)
                hp_log = get_params(logged_hp, int(fold), "rf_context_plus_logged")
                m = make_model(hp_log, seed=42)
                m.fit(make_X(df.iloc[tr], df.iloc[tr][NUTS].to_numpy(float)), y[tr])
                donor_resid = df.iloc[tr][[f"resid_ResNet50_{nut}" for nut in NUTS]].to_numpy(float)
                train_pool = build_pools(df, tr, tr, True, k)
                test_pool = build_pools(df, te, tr, False, k)
                for rep in range(N_REPS):
                    rng = np.random.default_rng(SEED_BASE + int(fold) * 100000 + rep * 100)
                    _ = draw_residuals(df, tr, tr, donor_resid, train_pool, "conditional_joint", rng)
                    e = draw_residuals(df, te, tr, donor_resid, test_pool, "conditional_joint", rng)
                    arr[rep, te] = m.predict(make_X(df.iloc[te], df.iloc[te][NUTS].to_numpy(float) + e))
        mse = np.mean((arr - y[None, :]) ** 2, axis=0)
        boot = participant_bootstrap_delta(y, base_pred, mse, groups, PAIR_BOOT_B, 12000 + k)
        r = np.sqrt(np.mean((arr - y[None, :]) ** 2, axis=1))
        k_rows.append({"k_neighbors": k, "RMSE": np.sqrt(np.mean(mse)),
                       "delta_RMSE_vs_logged": np.sqrt(np.mean(mse)) - base_rmse,
                       "cluster_bootstrap_CI_low": np.quantile(boot, .025),
                       "cluster_bootstrap_CI_high": np.quantile(boot, .975),
                       "replicate_RMSE_mean": r.mean(), "replicate_RMSE_SD": r.std(ddof=1)})

    # Write outputs.
    pd.DataFrame(metric_rows).to_csv(ROOT / "AC_empirical_residual_bootstrap_metrics.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(ROOT / "AC_pairwise_cluster_bootstrap.csv", index=False)
    pd.DataFrame(fidelity_rows).to_csv(ROOT / "AC_residual_sampler_fidelity.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(ROOT / "AC_residual_crossnutrient_correlations.csv", index=False)
    pd.DataFrame(icc_rows).to_csv(ROOT / "AC_participant_residual_ICC.csv", index=False)
    pd.DataFrame(k_rows).to_csv(ROOT / "AC_neighbor_k_sensitivity.csv", index=False)
    pd.DataFrame(fold_audit).to_csv(ROOT / "AC_fold_audit.csv", index=False)
    audit_df.to_csv(ROOT / "AC_full_context_reproduction_audit.csv", index=False)

    out = pd.DataFrame({"row_id": df.row_id, "participant": df[GROUP], "outer_fold": df.outer_fold,
                        "observed_PPGR": y, "logged_baseline": base_pred})
    for source in SOURCES:
        for cond in ["actual_frozen", "actual_retrained"]:
            out[f"{source}_{cond}"] = pred_store[f"{source}_{cond}"]
    for key, arr in rep_store.items():
        out[f"{key}_mean_prediction"] = arr.mean(axis=0)
    out.to_csv(ROOT / "AC_OOF_predictions_and_residual_bootstrap_means.csv", index=False)

    rep_rows = []
    for key, arr in rep_store.items():
        for rep in range(N_REPS):
            rep_rows.append({"condition": key, "replicate": rep + 1, "RMSE": rmse(y, arr[rep])})
    pd.DataFrame(rep_rows).to_csv(ROOT / "AC_residual_bootstrap_replicate_RMSE.csv", index=False)

    residual_long = []
    for source in SOURCES:
        for rep in range(N_REPS):
            for j, nutrient in enumerate(NUTS):
                residual_long.append(pd.DataFrame({
                    "row_id": df.row_id, "participant": df[GROUP], "outer_fold": df.outer_fold,
                    "model": source, "replicate": rep + 1, "nutrient": nutrient,
                    "generated_test_residual": generated_test[source][rep, :, j]
                }))
    pd.concat(residual_long, ignore_index=True).to_csv(ROOT / "AC_generated_test_residual_draws.csv", index=False)

    manifest = {
        "stage": "Stage AC empirical observed-discrepancy resampling in full-context PPGR model",
        "sample": {"meals": len(df), "participants": int(df[GROUP].nunique()), "outer_folds": 5,
                   "split_unit": "participant"},
        "outcome": "PPGR_primary_raw; Libre positive iAUC 0-120 min",
        "full_context_features": {"nutrition": NUTS, "numeric_context": NUM_CONTEXT, "categorical_context": CAT_CONTEXT},
        "residual_definition": "image prediction minus logged nutrition; observed discrepancy, not weighed gold-standard error",
        "sampler": {"donors": "outer-training participants only", "conditional_metric": "standardized four-nutrient Euclidean distance",
                    "k_neighbors": K_NEIGHBORS, "whole_vector_resampling": True,
                    "training_target_exclusion": "donors from same participant excluded"},
        "models": {"RandomForestRegressor": {"n_estimators": N_TREES, "random_state_baseline": 42,
                   "fold_specific_hyperparameters": "Stage 1A logged and Stage 1C ResNet50 image inner-CV selected settings"},
                   "CalorieK": "uses ResNet50 fold-specific image hyperparameters; exploratory, not separately tuned"},
        "replicates": N_REPS,
        "limitations": [
            "Logged nutrition is not weighed gold-standard intake.",
            "Empirical discrepancy bootstrap is a diagnostic method, not a deployable prediction algorithm.",
            "CalorieK hyperparameters are transferred from ResNet50 and its model comparison is exploratory.",
            "Reconstructed RF preprocessing/estimator details are close to, but not bitwise identical with, the original source model."
        ]
    }
    (ROOT / "AC_run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Stage AC completed. See AC_*.csv and AC_run_manifest.json.")

if __name__ == "__main__":
    main()
