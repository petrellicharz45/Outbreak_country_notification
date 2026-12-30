"""Table 1: outcome rates by region, income and period; predictor medians by outcome.
Usage: python src/table1.py out_primary"""
import sys, json, pandas as pd
out = sys.argv[1]; P = pd.read_csv(f'{out}/panel.csv'); y = 'y_next_specific'
P['period'] = pd.cut(P.outcome_year, [1996, 2005, 2011, 2017, 2021, 2025], labels=['1997\u20132005', '2006\u20132011', '2012\u20132017', '2018\u20132021', '2022\u20132025'])
rows = []
for title, col, order in [('World Bank region', 'wb_region', sorted(P.wb_region.dropna().unique())),
                          ('Income group', 'income', ['Low income', 'Lower middle income', 'Upper middle income', 'High income']),
                          ('Outcome year', 'period', list(P.period.cat.categories))]:
    rows.append({'Characteristic': title, 'Country-years': '', 'With report next year': '', '%': ''})
    for v in order:
        s = P.loc[P[col] == v, y]
        rows.append({'Characteristic': '   ' + str(v), 'Country-years': str(len(s)), 'With report next year': str(int(s.sum())), '%': f'{100 * s.mean():.1f}'})
json.dump(rows, open(f'{out}/table1a.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
def iqr(s, sc=1, fmt='{:,.1f}'):
    q = (s.dropna() * sc).quantile([.5, .25, .75]).tolist()
    f = lambda v: fmt.format(v).replace('-', '-')
    return f'{f(q[0])} ({f(q[1])}\u2013{f(q[2])})'
spec = [('Country-specific report in current year, %', None), ('Population, millions', ('population', 1e-6, '{:,.1f}')),
        ('GDP per capita, constant US$', ('gdp_pc', 1, '{:,.0f}')), ('Under-5 mortality per 1,000', ('u5_mortality', 1, '{:,.0f}')),
        ('Measles vaccine coverage, %', ('measles_vacc_pct', 1, '{:,.0f}')), ('Air passengers carried, millions', ('air_passengers', 1e-6, '{:,.1f}')),
        ('Government effectiveness (estimate)', ('wgi_ge', 1, '{:.2f}')), ('Voice and accountability (estimate)', ('wgi_va', 1, '{:.2f}'))]
rows = []
for lab, s in spec:
    r = {'Predictor': lab}
    for k, g in [('No report next year', P[P[y] == 0]), ('Report next year', P[P[y] == 1])]:
        r[k] = f'{100 * g.any_t.mean():.1f}%' if s is None else iqr(g[s[0]], s[1], s[2])
    rows.append(r)
json.dump(rows, open(f'{out}/table1b.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print('ok')
