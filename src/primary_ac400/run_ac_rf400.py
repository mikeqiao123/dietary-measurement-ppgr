"""ResNet50 AC protocol correction. Read README and CODEX_REVIEW_PROMPT before use."""
from pathlib import Path
from datetime import datetime
import argparse, hashlib, importlib.util, json, platform, subprocess, sys, zipfile
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
INP = ROOT / 'inputs'
N = ['Calories', 'Carbs', 'Protein', 'Fat']
IMAGE = ['image_pred_Calories', 'image_pred_Carbs', 'image_pred_Protein', 'image_pred_Fat']
MODES = ['conditional_joint', 'unconditional_joint',
         'conditional_marginal_independent', 'centered_conditional_joint']
YCOL = 'PPGR_primary_raw'
MODEL_SEED = 20260927
MC_SEED = 20261112
REPS = 20
K = 20
TOL = 1e-8

def load(name, filename):
    path = ROOT / 'original_scripts' / filename
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Extract the complete package; keep inputs/ and original_scripts/ next to this script.')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

ORIG = load('orig_stage1a', 'CGMacros_Stage1A_Logged_Nutrition_PPGR_Benchmark.py')
LEGACY = load('legacy_ac', 'StageAC_legacy_reference.py')

def environment():
    import scipy, joblib, threadpoolctl
    return {'python': sys.version, 'sklearn': sklearn.__version__,
            'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
            'joblib': joblib.__version__, 'threadpoolctl': threadpoolctl.__version__,
            'platform': platform.platform()}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fingerprint():
    paths = list(INP.glob('*')) + list((ROOT/'original_scripts').glob('*.py'))
    paths += [Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths) if p.is_file()}

def params(tab, fold, name):
    rows = tab[(tab.outer_fold.astype(int) == fold) & (tab.model == name)]
    if len(rows) != 1:
        raise ValueError(f'Expected one parameter row for {fold}, {name}')
    return json.loads(rows.iloc[0].best_params_json)

def model(hp, seed):
    # Original Stage1A model factory; numeric order and dense one-hot encoding preserved.
    m, _ = ORIG.make_rf(ORIG.CONTEXT_NUM + N, ORIG.CONTEXT_CAT, seed)
    return m.set_params(**hp, model__n_jobs=1)

def frame(d, macros):
    return LEGACY.make_X(d, macros)

def data():
    d = pd.read_csv(INP/'primary_modeling_master.csv')
    image = pd.read_csv(INP/'image_nutrition_predictions_1378.csv')
    folds = pd.read_csv(INP/'frozen_outer_fold_assignment.csv')
    official = pd.read_csv(INP/'stage1c_original_oof_predictions.csv')
    for x in [d, image, folds, official]:
        x['timestamp'] = pd.to_datetime(x.timestamp, errors='raise').astype(str)
    keys = ['participant', 'timestamp']
    original_order = d.row_id.to_numpy().copy()
    d = d.merge(image[['row_id']+keys+IMAGE], on=['row_id']+keys, validate='one_to_one', how='left')
    d = d.merge(folds[keys+['outer_fold']], on=keys, validate='one_to_one', how='left')
    # Never regenerate frozen participant folds or silently sort the training rows.
    assert np.array_equal(original_order, d.row_id.to_numpy())
    assert d.row_id.is_unique and d.row_id.is_monotonic_increasing
    assert len(d) == 1378 and d.participant.nunique() == 45
    assert d.groupby('participant').outer_fold.nunique().eq(1).all()
    assert d.groupby('outer_fold').size().to_dict() == {1:262, 2:280, 3:279, 4:280, 5:277}
    assert d.groupby('outer_fold').participant.nunique().eq(9).all()
    required = ORIG.CONTEXT_NUM + ORIG.CONTEXT_CAT + N + IMAGE + [YCOL, 'outer_fold']
    assert not d[required].isna().any().any()
    assert np.isfinite(d[ORIG.CONTEXT_NUM+N+IMAGE+[YCOL]].to_numpy(float)).all()
    official = d[['row_id']+keys].merge(official, on=keys, validate='one_to_one', how='left')
    assert len(official) == len(d)
    assert np.array_equal(official.outer_fold.to_numpy(), d.outer_fold.to_numpy())
    assert np.allclose(official.observed_PPGR.to_numpy(), d[YCOL].to_numpy(), rtol=0, atol=TOL)
    hpl = pd.read_csv(INP/'stage1a_logged_inner_hyperparameters.csv')
    hpi = pd.read_csv(INP/'stage1c_image_inner_hyperparameters.csv')
    return d, official, hpl, hpi

def split(d, fold):
    tr = np.flatnonzero(d.outer_fold.to_numpy() != fold)
    te = np.flatnonzero(d.outer_fold.to_numpy() == fold)
    assert set(d.iloc[tr].participant).isdisjoint(d.iloc[te].participant)
    return tr, te

def gate(d, official, hpl, hpi, out):
    y = d[YCOL].to_numpy(float)
    values = {s:np.full(len(d), np.nan) for s in ['logged', 'actual_frozen', 'actual_retrained']}
    cached_models = {}
    for fold in range(1, 6):
        tr, te = split(d, fold)
        ml = model(params(hpl, fold, 'rf_context_plus_logged'), MODEL_SEED+fold)
        mi = model(params(hpi, fold, 'rf_context_plus_image'), MODEL_SEED+fold)
        ml.fit(frame(d.iloc[tr], d.iloc[tr][N].to_numpy(float)), y[tr])
        mi.fit(frame(d.iloc[tr], d.iloc[tr][IMAGE].to_numpy(float)), y[tr])
        values['logged'][te] = ml.predict(frame(d.iloc[te], d.iloc[te][N].to_numpy(float)))
        values['actual_frozen'][te] = ml.predict(frame(d.iloc[te], d.iloc[te][IMAGE].to_numpy(float)))
        values['actual_retrained'][te] = mi.predict(frame(d.iloc[te], d.iloc[te][IMAGE].to_numpy(float)))
        cached_models[fold] = ml
        print(f'Baseline gate: fold {fold}/5', flush=True)
    rows = []
    for label, target in [('logged','rf_context_plus_logged'), ('actual_retrained','rf_context_plus_image')]:
        diff = abs(values[label] - official[target].to_numpy(float))
        passed = bool(np.isfinite(diff).all() and (diff <= TOL).all())
        rows.append({'condition':label, 'n':len(d), 'RMSE':float(np.sqrt(np.mean((y-values[label])**2))),
                     'official_RMSE':float(np.sqrt(np.mean((y-official[target].to_numpy(float))**2))),
                     'max_abs_difference':float(diff.max()), 'n_above_tolerance':int((diff>TOL).sum()),
                     'tolerance':TOL, 'passed':passed})
    pd.DataFrame(rows).to_csv(out/'baseline_gate.csv', index=False)
    table = d[['row_id','participant','timestamp','outer_fold']].copy()
    table['observed_PPGR'] = y
    for label, arr in values.items(): table[label] = arr
    table['official_logged'] = official.rf_context_plus_logged.to_numpy()
    table['official_image_retrained'] = official.rf_context_plus_image.to_numpy()
    table.to_csv(out/'baseline_predictions.csv', index=False)
    if not all(r['passed'] for r in rows):
        raise RuntimeError('BASELINE GATE FAILED: no residual simulation was run. Return the output ZIP for review. Use the verified opencv environment; do not change seeds to force a match.')
    print('BASELINE GATE PASSED: every logged and ResNet50 prediction within 1e-8.', flush=True)
    return values, cached_models

def simulate_fold(d, hpi, fold, ml, reps):
    tr, te = split(d, fold)
    y = d[YCOL].to_numpy(float)
    train_mac = d.iloc[tr][N].to_numpy(float)
    test_mac = d.iloc[te][N].to_numpy(float)
    donor_e = d.iloc[tr][IMAGE].to_numpy(float) - train_mac
    train_pool = LEGACY.build_pools(d, tr, tr, True, K)
    test_pool = LEGACY.build_pools(d, te, tr, False, K)
    for pos, pool in enumerate([train_pool['joint']]+list(train_pool['marginal'])):
        assert pool.shape == (len(tr), K)
        assert (d.iloc[tr].participant.to_numpy()[:,None] != d.iloc[tr].participant.to_numpy()[pool]).all()
    assert test_pool['joint'].shape == (len(te), K)
    store = {m+'_frozen':np.empty((reps, len(te))) for m in MODES}
    store['conditional_joint_retrained'] = np.empty((reps, len(te)))
    generated = np.empty((reps, len(te), 4))
    hp = params(hpi, fold, 'rf_context_plus_image')
    for rep in range(reps):
        # Preserve old AC ResNet50 RNG order, including ablation draws after training.
        rng = np.random.default_rng(MC_SEED+fold*100000+rep*100)
        etr = LEGACY.draw_residuals(d, tr, tr, donor_e, train_pool, 'conditional_joint', rng)
        ete = LEGACY.draw_residuals(d, te, tr, donor_e, test_pool, 'conditional_joint', rng)
        generated[rep] = ete
        empirical_test = frame(d.iloc[te], test_mac+ete)
        store['conditional_joint_frozen'][rep] = ml.predict(empirical_test)
        # Preserve historical MC forest seeds; these are distinct from actual-input baseline seeds.
        mr = model(hp, MC_SEED+rep*100+fold)
        mr.fit(frame(d.iloc[tr], train_mac+etr), y[tr])
        store['conditional_joint_retrained'][rep] = mr.predict(empirical_test)
        for mode in MODES[1:]:
            e = LEGACY.draw_residuals(d, te, tr, donor_e, test_pool, mode, rng)
            store[mode+'_frozen'][rep] = ml.predict(frame(d.iloc[te], test_mac+e))
        print(f'Fold {fold}/5: replicate {rep+1}/{reps}', flush=True)
    for k in [10, 50]:
        ptr = LEGACY.build_pools(d, tr, tr, True, k)
        pte = LEGACY.build_pools(d, te, tr, False, k)
        arr = np.empty((reps, len(te)))
        for rep in range(reps):
            rng = np.random.default_rng(MC_SEED+fold*100000+rep*100)
            LEGACY.draw_residuals(d, tr, tr, donor_e, ptr, 'conditional_joint', rng)
            e = LEGACY.draw_residuals(d, te, tr, donor_e, pte, 'conditional_joint', rng)
            arr[rep] = ml.predict(frame(d.iloc[te], test_mac+e))
        store[f'conditional_joint_k{k}_frozen'] = arr
    assert np.isfinite(generated).all() and all(np.isfinite(v).all() for v in store.values())
    return {'test_indices':te, 'generated_test_discrepancies':generated, **store}

def validate_checkpoint(z, d, fold, reps):
    """Reject partial/broadcastable checkpoints before reuse or aggregation."""
    te = split(d, fold)[1]
    expected = {m+'_frozen': (reps, len(te)) for m in MODES}
    expected.update(conditional_joint_retrained=(reps, len(te)),
                    conditional_joint_k10_frozen=(reps, len(te)),
                    conditional_joint_k50_frozen=(reps, len(te)),
                    generated_test_discrepancies=(reps, len(te), 4),
                    test_indices=(len(te),))
    if set(z.files) != set(expected):
        raise ValueError(f'Fold {fold}: checkpoint keys do not match schema')
    for key, shape in expected.items():
        a = z[key]
        if a.shape != shape or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
            raise ValueError(f'Fold {fold}: invalid checkpoint array {key}; expected {shape}')
    if not np.issubdtype(z['test_indices'].dtype, np.integer) or not np.array_equal(z['test_indices'], te):
        raise ValueError(f'Fold {fold}: checkpoint test indices differ')

def summarize(d, values, out, boot):
    y = d[YCOL].to_numpy(float)
    groups = d.participant.astype(str).to_numpy()
    reps_store = {}
    generated = np.empty((REPS, len(d), 4))
    for fold in range(1, 6):
        with np.load(out/f'fold_{fold}.npz', allow_pickle=False) as z:
            validate_checkpoint(z, d, fold, REPS)
            te = z['test_indices']
            generated[:,te,:] = z['generated_test_discrepancies']
            for key in z.files:
                if key not in ['test_indices','generated_test_discrepancies']:
                    if key not in reps_store: reps_store[key] = np.full((REPS,len(d)), np.nan)
                    reps_store[key][:,te] = z[key]
    assert np.isfinite(generated).all() and all(np.isfinite(v).all() for v in reps_store.values())
    np.savez_compressed(out/'all_replicate_predictions.npz', row_id=d.row_id.to_numpy(),
                        generated_test_discrepancies=generated, **reps_store)
    mse = {name:(y-pred)**2 for name,pred in values.items()}
    mse.update({name:np.mean((arr-y[None,:])**2, axis=0) for name,arr in reps_store.items()})
    metric_rows, rep_rows = [], []
    base_rmse = np.sqrt(np.mean(mse['logged']))
    for i,(key,v) in enumerate(mse.items()):
        ci = LEGACY.participant_bootstrap_delta(y, values['logged'], v, groups, boot, MC_SEED+i)
        row = {'condition':key, 'pooled_RMSE':float(np.sqrt(v.mean())),
               'delta_RMSE_vs_logged':float(np.sqrt(v.mean())-base_rmse),
               'participant_bootstrap_CI_low':float(np.quantile(ci,.025)),
               'participant_bootstrap_CI_high':float(np.quantile(ci,.975))}
        if key in reps_store:
            r = np.sqrt(np.mean((reps_store[key]-y[None,:])**2, axis=1))
            row.update(replicate_RMSE_mean=float(r.mean()), replicate_RMSE_SD=float(r.std(ddof=1)))
            rep_rows.extend({'condition':key,'replicate':j+1,'RMSE':float(v)} for j,v in enumerate(r))
        metric_rows.append(row)
    pd.DataFrame(metric_rows).to_csv(out/'metrics.csv', index=False)
    pd.DataFrame(rep_rows).to_csv(out/'replicate_RMSE.csv', index=False)
    pairs = [('conditional_joint_frozen','actual_frozen'),
             ('conditional_joint_retrained','actual_retrained'),
             ('conditional_joint_frozen','unconditional_joint_frozen'),
             ('conditional_joint_frozen','centered_conditional_joint_frozen'),
             ('conditional_joint_frozen','conditional_marginal_independent_frozen')]
    pair_rows=[]
    for i,(a,b) in enumerate(pairs):
        ci = LEGACY.paired_cluster_bootstrap(mse[a],mse[b],groups,boot,9000+i)
        pair_rows.append({'condition_A':a,'condition_B':b,
                          'delta_RMSE_A_minus_B':float(np.sqrt(mse[a].mean())-np.sqrt(mse[b].mean())),
                          'CI_low':float(np.quantile(ci,.025)), 'CI_high':float(np.quantile(ci,.975))})
    pd.DataFrame(pair_rows).to_csv(out/'pairwise_contrasts.csv', index=False)
    # This is descriptive fidelity, not outcome-interval calibration.
    actual = d[IMAGE].to_numpy(float)-d[N].to_numpy(float)
    gen = generated.reshape(-1,4)
    rows=[]
    for j,n in enumerate(N):
        rows.append({'nutrient':n,'actual_mean':float(actual[:,j].mean()),
                     'generated_mean':float(gen[:,j].mean()),'actual_SD':float(actual[:,j].std(ddof=1)),
                     'generated_SD':float(gen[:,j].std(ddof=1)),
                     'actual_spearman_vs_logged':pd.Series(actual[:,j]).corr(d[n],method='spearman'),
                     'generated_spearman_vs_logged':pd.Series(gen[:,j]).corr(pd.Series(np.tile(d[n].to_numpy(),REPS)),method='spearman')})
    pd.DataFrame(rows).to_csv(out/'sampler_fidelity.csv', index=False)
    corr=[]
    ca,cg=np.corrcoef(actual.T),np.corrcoef(gen.T)
    for i in range(4):
        for j in range(i+1,4):corr.append({'pair':N[i]+'-'+N[j],'actual_correlation':float(ca[i,j]),'generated_correlation':float(cg[i,j])})
    pd.DataFrame(corr).to_csv(out/'crossnutrient_correlations.csv',index=False)

def pack(out):
    archive = out.parent/(out.name+'_RETURN.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for relative, digest in fingerprint().items():
            p = ROOT/relative
            if sha(p) != digest:
                raise RuntimeError(f'Source changed while packing: {relative}')
            z.write(p, 'provenance/'+relative)
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p, p.relative_to(out))
    print(f'RETURN FILE: {archive}', flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true', help='Run only strict baseline gate, no Monte Carlo.')
    args = parser.parse_args()
    out = ROOT/'results'/'run_primary'
    out.mkdir(parents=True, exist_ok=True)
    config = {'stage':'AC_RF400_ResNet50_protocol_correction','reps':REPS,'k':K,'trees':400,
              'model_seed':MODEL_SEED,'MC_seed':MC_SEED,'gate_tolerance':TOL,
              'bootstrap_replicates':3000,'environment':environment(),'hashes':fingerprint(),
              'scope':'ResNet50 only; original saved fold hyperparameters; no retuning or AG selection',
              'reference':'Observed image-minus-logged discrepancies; not weighed intake errors',
              'inference':'Meal-weighted OOF RMSE; participant cluster bootstrap conditional on fitted OOF models; no refit uncertainty; no equivalence claim',
              'deployability':'Retrospective diagnosis: neighbour distances require target logged nutrients'}
    manifest = out/'run_manifest.json'
    if manifest.exists():
        old=json.loads(manifest.read_text(encoding='utf-8'))
        if old != config:
            raise RuntimeError('Existing run has a different code/input/environment fingerprint. Preserve it by renaming results/run_primary before starting a new run.')
    else: manifest.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True)
        (out/'pip_freeze.txt').write_text(freeze.stdout+'\n'+freeze.stderr,encoding='utf-8')
        d, official, hpl, hpi = data()
        values, models = gate(d, official, hpl, hpi, out)
        if args.check_only:
            (out/'status.json').write_text(json.dumps({'status':'baseline_gate_passed_only','full_residual_run':False}),encoding='utf-8')
            return
        for fold in range(1,6):
            target=out/f'fold_{fold}.npz'
            if target.exists():
                with np.load(target,allow_pickle=False) as z:
                    validate_checkpoint(z, d, fold, REPS)
                print(f'Reusing validated checkpoint for fold {fold}',flush=True)
                continue
            result=simulate_fold(d,hpi,fold,models[fold],REPS)
            tmp=out/f'fold_{fold}_pending.npz'
            np.savez_compressed(tmp,**result)
            with np.load(tmp, allow_pickle=False) as z:
                validate_checkpoint(z, d, fold, REPS)
            tmp.replace(target)
            print(f'Checkpoint saved for fold {fold}',flush=True)
        summarize(d,values,out,3000)
        (out/'status.json').write_text(json.dumps({'status':'complete','full_residual_run':True}),encoding='utf-8')
    except Exception as e:
        (out/'status.json').write_text(json.dumps({'status':'failed','exception_type':type(e).__name__,'message':str(e)}),encoding='utf-8')
        raise
    finally:
        pack(out)

if __name__ == '__main__':
    main()
