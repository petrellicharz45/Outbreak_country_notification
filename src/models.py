"""Models and validation for country-year prediction of WHO-notified outbreaks.
Usage: python models.py <outdir>
"""
import sys, json, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from xgboost import XGBClassifier
import statsmodels.api as sm
warnings.filterwarnings('ignore')
out = sys.argv[1]
SEED = 2026
P = pd.read_csv(f'{out}/panel.csv')
import os
YCOL = os.environ.get('YCOL', 'y_next')
P['y_next'] = P[YCOL]

HIST = ['any_t', 'n_t', 'any_past3', 'any_past10', 'years_since', 'subregion_share_t', 'global_count_t']
WDI = ['log_gdp_pc', 'log_population', 'log_pop_density', 'urban_pct', 'health_exp_pct_gdp', 'dpt3_pct', 'measles_vacc_pct',
       'water_basic_pct', 'sanitation_basic_pct', 'u5_mortality', 'log_tourist_arrivals', 'log_air_passengers', 'forest_pct', 'agri_land_pct']
WGI = ['wgi_va', 'wgi_pv', 'wgi_ge', 'wgi_rq', 'wgi_rl', 'wgi_cc']
ALL = HIST + WDI + WGI
HIST_BASE = ['any_t', 'any_past3', 'any_past10', 'years_since']

def lr():
    return Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True)), ('sc', StandardScaler()),
                     ('m', LogisticRegression(max_iter=5000))])
def models():
    return {
        'History only': (lr(), {'m__C': [0.01, 0.1, 1]}, HIST_BASE),
        'Penalised logistic regression': (lr(), {'m__C': [0.003, 0.01, 0.03, 0.1, 0.3, 1]}, ALL),
        'Random forest': (Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True)),
                                    ('m', RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=2))]),
                          {'m__max_depth': [6, 12], 'm__min_samples_leaf': [5, 20], 'm__max_features': ['sqrt', 0.4]}, ALL),
        'XGBoost': (XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8, eval_metric='logloss',
                                  random_state=SEED, n_jobs=2, verbosity=0),
                    {'max_depth': [2, 4], 'learning_rate': [0.03, 0.1], 'min_child_weight': [1, 10]}, ALL),
    }

def fit(m, grid, X, y, groups):
    gs = GridSearchCV(m, grid, scoring='average_precision', cv=GroupKFold(5), n_jobs=1, refit=True)
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, gs.best_params_

def cal(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    inter = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(inter), float(slope)

def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    ci, cs = cal(y, p)
    return dict(n=int(len(y)), events=int(y.sum()), prevalence=float(y.mean()), auroc=float(roc_auc_score(y, p)),
                auprc=float(average_precision_score(y, p)), brier=float(brier_score_loss(y, p)),
                cal_intercept=ci, cal_slope=cs, mean_pred=float(p.mean()))

def boot_ci(y, p, groups, B=1000, seed=SEED):
    """Cluster bootstrap by country."""
    rng = np.random.default_rng(seed); ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
    a, b = [], []
    for _ in range(B):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if y[s].min() == y[s].max(): continue
        a.append(roc_auc_score(y[s], p[s])); b.append(average_precision_score(y[s], p[s]))
    return [float(np.quantile(a, .025)), float(np.quantile(a, .975))], [float(np.quantile(b, .025)), float(np.quantile(b, .975))]

if __name__ == '__main__':
    res = {}
    # ---------- 1. temporal validation: train outcome years <=2017, test 2018-2025 ----------
    tr = P.outcome_year <= 2017; te = ~tr
    preds = P.loc[te, ['iso3', 'country', 'wb_region', 'income', 'year', 'outcome_year', 'y_next', 'y_next_nopand']].copy()
    tuned = {}
    for name, (m, grid, feats) in models().items():
        est, bp = fit(m, grid, P.loc[tr, feats], P.loc[tr, 'y_next'].values, P.loc[tr, 'iso3'].values)
        tuned[name] = bp
        p = est.predict_proba(P.loc[te, feats])[:, 1]; preds[name] = p
        y = P.loc[te, 'y_next'].values; g = P.loc[te, 'iso3'].values
        r = metrics(y, p); r['auroc_ci'], r['auprc_ci'] = boot_ci(y, p, g)
        for lab, sel in [('2018-2021', preds.outcome_year <= 2021), ('2022-2025', preds.outcome_year >= 2022)]:
            r[lab] = metrics(y[sel.values], p[sel.values])
        res[name] = r
        print(name, round(r['auroc'], 3), round(r['auprc'], 3), r['auroc_ci'], flush=True)
    preds.to_csv(f'{out}/temporal_preds.csv', index=False)
    json.dump(dict(train_n=int(tr.sum()), train_events=int(P.loc[tr, 'y_next'].sum()), results=res, tuned=tuned),
              open(f'{out}/temporal.json', 'w'), indent=1)

    # ---------- 2. rolling-origin: each outcome year 2008-2025 predicted from all earlier years ----------
    roll = []
    for name in ['History only', 'Penalised logistic regression', 'XGBoost']:
        m, grid, feats = models()[name]
        bp = tuned[name]
        for Y in range(2008, 2026):
            trn = P.outcome_year < Y; tst = P.outcome_year == Y
            mm = m.set_params(**bp)
            mm.fit(P.loc[trn, feats], P.loc[trn, 'y_next'])
            p = mm.predict_proba(P.loc[tst, feats])[:, 1]; y = P.loc[tst, 'y_next'].values
            roll.append(dict(model=name, outcome_year=Y, n=int(tst.sum()), events=int(y.sum()),
                             auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)),
                             mean_pred=float(p.mean()), observed=float(y.mean())))
        print('rolling', name, flush=True)
    pd.DataFrame(roll).to_csv(f'{out}/rolling.csv', index=False)

    # ---------- 3. leave-one-region-out (all years) ----------
    lro = []
    for reg in sorted(P.wb_region.unique()):
        trn = P.wb_region != reg; tst = ~trn
        for name in ['History only', 'Penalised logistic regression', 'XGBoost']:
            m, grid, feats = models()[name]
            mm = m.set_params(**tuned[name]); mm.fit(P.loc[trn, feats], P.loc[trn, 'y_next'])
            p = mm.predict_proba(P.loc[tst, feats])[:, 1]; y = P.loc[tst, 'y_next'].values
            r = metrics(y, p); r.update(model=name, region=reg); lro.append(r)
        print('LORO', reg, flush=True)
    pd.DataFrame(lro).to_csv(f'{out}/leave_region_out.csv', index=False)

    # ---------- 4. sensitivity: 5-country threshold for multi-country reports; structural predictors only ----------
    sens = {}
    for label, ycol, feats_override in [('Multi-country threshold of 5 countries', 'y_next_specific5', None),
                                        ('No outbreak-history predictors', 'y_next', WDI + WGI)]:
        sens[label] = {}
        for name in ['History only', 'Penalised logistic regression', 'XGBoost']:
            m, grid, feats = models()[name]
            if feats_override and name == 'History only': continue
            feats = feats_override or feats
            est, _ = fit(m, grid, P.loc[tr, feats], P.loc[tr, ycol].values, P.loc[tr, 'iso3'].values)
            p = est.predict_proba(P.loc[te, feats])[:, 1]
            yy = P.loc[te, ycol].values; r = metrics(yy, p)
            for lab, sel in [('2018-2021', (P.loc[te, 'outcome_year'] <= 2021).values), ('2022-2025', (P.loc[te, 'outcome_year'] >= 2022).values)]:
                r[lab] = metrics(yy[sel], p[sel])
            sens[label][name] = r
        print('sens', label, flush=True)
    json.dump(sens, open(f'{out}/sensitivity.json', 'w'), indent=1)
