"""Paired AUROC differences (country-cluster bootstrap) and top-20% operating point.
Usage: python src/compare.py out_primary out_all"""
import sys, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
SEED, B = 2026, 2000
M = ['History only', 'Penalised logistic regression', 'Random forest', 'XGBoost']
PAIRS = [(M[1], M[0]), (M[3], M[0]), (M[2], M[0]), (M[3], M[1]), (M[2], M[1])]
res = {}
for out in sys.argv[1:]:
    tp = pd.read_csv(f'{out}/temporal_preds.csv'); y = tp.y_next.values
    countries = tp.iso3.unique(); idx = {c: np.where(tp.iso3.values == c)[0] for c in countries}
    rng = np.random.default_rng(SEED); boots = []
    for _ in range(B):
        ii = np.concatenate([idx[c] for c in rng.choice(countries, len(countries), replace=True)])
        if y[ii].min() == y[ii].max(): continue
        boots.append({m: roc_auc_score(y[ii], tp[m].values[ii]) for m in M})
    r = {}
    for a, b in PAIRS:
        d = roc_auc_score(y, tp[a]) - roc_auc_score(y, tp[b]); bd = [x[a] - x[b] for x in boots]
        r[f'{a} vs {b}'] = [round(d, 3), round(float(np.percentile(bd, 2.5)), 3), round(float(np.percentile(bd, 97.5)), 3)]
    for m in M:
        p = tp[m].values; f = p >= np.quantile(p, 0.8)
        r[f'top20 {m}'] = {'flagged': int(f.sum()), 'detected': int(y[f].sum()), 'sens': round(y[f].sum() / y.sum(), 3), 'ppv': round(y[f].mean(), 3)}
    res[out.rstrip('/').split('/')[-1]] = r
json.dump(res, open(f'{sys.argv[1]}/diffs.json', 'w'), indent=1); print(json.dumps(res)[:400])
