"""SHAP for XGBoost trained on outcome years <=2017, explained on the 2018-2025 test set.
Usage: python explain.py <outdir>
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('YCOL', 'y_next_specific')   # SHAP is for the primary outcome; must be set before importing models
import numpy as np, pandas as pd, shap
import models as M
warnings.filterwarnings('ignore')
out = sys.argv[1]
P = M.P; t = json.load(open(f'{out}/temporal.json'))
tr = P.outcome_year <= 2017; te = ~tr
m, grid, feats = M.models()['XGBoost']
m.set_params(**t['tuned']['XGBoost']); m.fit(P.loc[tr, feats], P.loc[tr, 'y_next'])
X = P.loc[te, feats]
ex = shap.TreeExplainer(m); sv = ex.shap_values(X)          # log-odds scale
np.save(f'{out}/shap_test.npy', sv); X.to_csv(f'{out}/shap_X.csv', index=False)
P.loc[te, ['iso3', 'country', 'wb_region', 'income', 'outcome_year', 'y_next']].to_csv(f'{out}/shap_meta.csv', index=False)
imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
groups = {'Outbreak history': M.HIST, 'Socioeconomic and health system (WDI)': M.WDI, 'Governance (WGI)': M.WGI}
gimp = {g: float(np.abs(sv[:, [feats.index(f) for f in fs]].sum(1)).mean()) for g, fs in groups.items()}
# direction: correlation between feature value and SHAP value
direction = {}
for f in feats:
    x = X[f].values; s = sv[:, feats.index(f)]; ok = ~np.isnan(x)
    direction[f] = float(np.corrcoef(x[ok], s[ok])[0, 1]) if ok.sum() > 10 and np.std(x[ok]) > 0 else None
# stability: refit on 5 bootstrap samples of countries, rank correlation of importance
from scipy.stats import spearmanr
rng = np.random.default_rng(2026); ranks = []
cs = P.loc[tr, 'iso3'].unique()
for b in range(5):
    pick = rng.choice(cs, len(cs)); Ptr = pd.concat([P.loc[tr][P.loc[tr, 'iso3'] == c] for c in pick])
    mb = M.models()['XGBoost'][0].set_params(**t['tuned']['XGBoost']).fit(Ptr[feats], Ptr['y_next'])
    sb = shap.TreeExplainer(mb).shap_values(X); ranks.append(pd.Series(np.abs(sb).mean(0), index=feats))
rk = pd.DataFrame(ranks)
rho = [spearmanr(rk.iloc[i], rk.iloc[j]).correlation for i in range(5) for j in range(i + 1, 5)]
res = dict(base_value=float(ex.expected_value), importance=imp.to_dict(), group_importance=gimp, direction=direction,
           stability_rho_median=float(np.median(rho)), stability_rho_range=[float(min(rho)), float(max(rho))])
json.dump(res, open(f'{out}/shap.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
