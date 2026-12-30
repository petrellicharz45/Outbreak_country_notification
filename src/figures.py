"""Figures 1-5 and tables for paper 2.
Usage: python figures.py <primary_outdir> <all_outdir> <figdir>
"""
import sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
pri, allo, fd = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5})
COL = {'History only': '#9AA5B1', 'Penalised logistic regression': '#4A6FA5', 'Random forest': '#2E8B57', 'XGBoost': '#C0763A'}
P = pd.read_csv(f'{pri}/panel.csv')
LABEL = {'any_t': 'Outbreak this year', 'n_t': 'Number of outbreaks this year', 'any_past3': 'Outbreak years, past 3', 'any_past10': 'Outbreak years, past 10',
         'years_since': 'Years since last outbreak', 'subregion_share_t': 'Share of sub-region with outbreaks', 'global_count_t': 'Countries with outbreaks worldwide',
         'log_gdp_pc': 'GDP per capita (log)', 'log_population': 'Population (log)', 'log_pop_density': 'Population density (log)', 'urban_pct': 'Urban population (%)',
         'health_exp_pct_gdp': 'Health expenditure (% GDP)', 'dpt3_pct': 'DTP3 coverage (%)', 'measles_vacc_pct': 'Measles vaccine coverage (%)',
         'water_basic_pct': 'Basic drinking water (%)', 'sanitation_basic_pct': 'Basic sanitation (%)', 'u5_mortality': 'Under-5 mortality (per 1,000)',
         'log_tourist_arrivals': 'Tourist arrivals (log)', 'log_air_passengers': 'Air passengers (log)', 'forest_pct': 'Forest area (%)', 'agri_land_pct': 'Agricultural land (%)',
         'wgi_va': 'Voice and accountability', 'wgi_pv': 'Political stability', 'wgi_ge': 'Government effectiveness', 'wgi_rq': 'Regulatory quality',
         'wgi_rl': 'Rule of law', 'wgi_cc': 'Control of corruption'}
json.dump(LABEL, open(f'{fd}/labels.json', 'w'), indent=1)

# ---- Fig 1: countries with notifications per year ----
yr = P.groupby('outcome_year').agg(all=('y_next', 'sum'), spec=('y_next_specific', 'sum'))
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.plot(yr.index, yr['all'], '-o', ms=3, color='#B23A48', label='All WHO Disease Outbreak News reports')
ax.plot(yr.index, yr['spec'], '-o', ms=3, color='#4A6FA5', label='Country-specific reports (primary outcome)')
ax.axvspan(2017.5, 2025.5, color='#EEEEEE', zorder=0); ax.text(2021.5, yr['all'].max() * 0.97, 'Temporal test period', ha='center', fontsize=7.5, color='#555555')
for x, t in [(2009, 'H1N1 pandemic'), (2022, 'Multi-country\nreports increase')]:
    ax.annotate(t, (x, yr.loc[x, 'all']), (x - 4.5 if x == 2022 else x + 0.8, yr.loc[x, 'all'] * 0.92), fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.6))
ax.set_xlabel('Year'); ax.set_ylabel('Countries with ≥1 reported outbreak (of 217)')
ax.legend(frameon=False, fontsize=7.5, loc='upper left'); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{fd}/Fig1_trend.png', dpi=300); plt.close(fig)

# ---- Fig 2: ROC, PR, calibration (temporal test, primary) ----
tp = pd.read_csv(f'{pri}/temporal_preds.csv'); tj = json.load(open(f'{pri}/temporal.json'))['results']
y = tp.y_next.values; prev = y.mean()
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4))
for m, c in COL.items():
    f, t, _ = roc_curve(y, tp[m]); axs[0].plot(f, t, color=c, lw=1.3, label=f'{m} ({tj[m]["auroc"]:.2f})')
    pr, rc, _ = precision_recall_curve(y, tp[m]); axs[1].plot(rc, pr, color=c, lw=1.3, label=f'{m} ({tj[m]["auprc"]:.2f})')
    d = pd.DataFrame({'p': tp[m], 'y': y}); d['bin'] = pd.qcut(d.p.rank(method='first'), 10, labels=False)
    b = d.groupby('bin').agg(p=('p', 'mean'), o=('y', 'mean')); axs[2].plot(b.p, b.o, 'o-', color=c, ms=3, lw=1, label=m)
axs[0].plot([0, 1], [0, 1], ':', color='grey'); axs[0].set_xlabel('1 − specificity'); axs[0].set_ylabel('Sensitivity')
axs[1].axhline(prev, ls=':', color='grey'); axs[1].text(0.02, prev + 0.02, f'Prevalence {prev:.2f}', ha='left', fontsize=7, color='grey')
axs[1].set_xlabel('Recall'); axs[1].set_ylabel('Precision')
axs[2].plot([0, 1], [0, 1], ':', color='grey'); axs[2].set_xlim(0, 0.7); axs[2].set_ylim(0, 0.7)
axs[2].set_xlabel('Mean predicted probability (decile)'); axs[2].set_ylabel('Observed proportion')
for a, t in zip(axs, ['a  ROC curves (AUROC)', 'b  Precision–recall (AUPRC)', 'c  Calibration']):
    a.set_title(t, loc='left', fontweight='bold', fontsize=9); a.spines[['top', 'right']].set_visible(False)
axs[0].legend(frameon=False, fontsize=6.8, loc='lower right'); axs[1].legend(frameon=False, fontsize=6.8, loc='upper right')
fig.tight_layout(); fig.savefig(f'{fd}/Fig2_performance.png', dpi=300); plt.close(fig)

# ---- Fig 3: rolling-origin AUROC, primary vs all reports ----
rp = pd.read_csv(f'{pri}/rolling.csv'); ra = pd.read_csv(f'{allo}/rolling.csv')
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True)
for ax, r, t in [(axs[0], rp, 'a  Country-specific reports (primary)'), (axs[1], ra, 'b  All reports (secondary)')]:
    for m in ['History only', 'Penalised logistic regression', 'XGBoost']:
        d = r[r.model == m]; ax.plot(d.outcome_year, d.auroc, '-o', ms=3, color=COL[m], label=m)
    ax.axhline(0.5, ls=':', color='grey'); ax.set_title(t, loc='left', fontweight='bold', fontsize=9); ax.set_xlabel('Outcome year'); ax.set_xticks(range(2008, 2026, 2))
    ax.spines[['top', 'right']].set_visible(False); ax.set_ylim(0.45, 1.0)
axs[0].set_ylabel('AUROC'); axs[0].legend(frameon=False, fontsize=7, loc='lower left')
fig.tight_layout(); fig.savefig(f'{fd}/Fig3_rolling.png', dpi=300); plt.close(fig)

# ---- Fig 4: SHAP summary ----
sv = np.load(f'{pri}/shap_test.npy'); X = pd.read_csv(f'{pri}/shap_X.csv'); sj = json.load(open(f'{pri}/shap.json'))
imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values().tail(15)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={'width_ratios': [1, 1.4]})
gi = pd.Series(sj['group_importance']).sort_values()
axs[0].barh([g.replace(' (', '\n(') for g in gi.index], gi.values, color='#2E8B57')
for i, v in enumerate(gi.values): axs[0].text(v + 0.01, i, f'{v:.2f}', va='center', fontsize=7.5)
axs[0].set_xlabel('Mean |SHAP value| (log-odds)'); axs[0].set_title('a  Importance by predictor group', loc='left', fontweight='bold', fontsize=9)
rng = np.random.default_rng(0); ax = axs[1]
for i, f in enumerate(imp.index):
    v = X[f].values; vn = (v - np.nanmin(v)) / (np.nanmax(v) - np.nanmin(v) + 1e-9)
    col = plt.cm.coolwarm(np.where(np.isnan(vn), 0.5, vn)); col[np.isnan(vn)] = (0.75, 0.75, 0.75, 1)
    ax.scatter(sv[:, X.columns.get_loc(f)], i + rng.uniform(-0.3, 0.3, len(v)), c=col, s=4, alpha=0.6, lw=0)
ax.axvline(0, color='black', lw=0.6); ax.set_yticks(range(len(imp))); ax.set_yticklabels([LABEL[f] for f in imp.index], fontsize=7.3)
ax.set_xlabel('SHAP value (log-odds of a report next year)'); ax.set_title('b  Top 15 predictors', loc='left', fontweight='bold', fontsize=9)
sm = plt.cm.ScalarMappable(cmap='coolwarm'); cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01); cb.set_ticks([0, 1]); cb.set_ticklabels(['Low', 'High']); cb.set_label('Predictor value', fontsize=7.5)
for a in axs: a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{fd}/Fig4_shap_summary.png', dpi=300); plt.close(fig)

# ---- Fig 5: dependence plots for six predictors ----
top = list(pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False).index)
show = [f for f in top if f not in ('global_count_t',)][:5] + ['global_count_t']
fig, axs = plt.subplots(2, 3, figsize=(10, 5.8)); axs = axs.ravel()
for ax, f in zip(axs, show):
    x = X[f].values; s = sv[:, X.columns.get_loc(f)]
    ax.scatter(x + (rng.uniform(-0.15, 0.15, len(x)) if X[f].nunique() < 15 else 0), s, s=4, alpha=0.4, color='#4A6FA5', lw=0)
    ax.axhline(0, color='grey', lw=0.6); ax.set_xlabel(LABEL[f], fontsize=8); ax.set_ylabel('SHAP value', fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
for i, ax in enumerate(axs): ax.set_title('abcdef'[i], loc='left', fontweight='bold', fontsize=9)
fig.tight_layout(); fig.savefig(f'{fd}/Fig5_shap_dependence.png', dpi=300); plt.close(fig)
json.dump(show, open(f'{fd}/fig5_features.json', 'w'))
print('ok', show)
