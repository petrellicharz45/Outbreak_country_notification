"""Build country-year panel: WHO DON outbreaks (outcome t+1) with predictors at t.
Usage: python prep.py <rawdir> <outdir>
"""
import sys, json
import numpy as np, pandas as pd
raw, out = sys.argv[1], sys.argv[2]
info = {}

# ---- outbreaks (non-COVID) ----
o = pd.read_csv(f'{raw}/outbreaks_10102026.csv')
covid = o.Disease.str.contains('COVID', case=False, na=False) | o.DONs.astype(str).str.contains('Dashboard', na=False)
info['records_total'] = len(o); info['records_covid'] = int(covid.sum())
o = o[~covid].copy(); o['Year'] = o.Year.astype(int)
info['records_noncovid'] = len(o)
# flag multi-country pandemic events (H1N1 2009 and mpox 2022) for sensitivity analysis
pand = (((o.Year == 2009) & o.Disease.str.contains('Influenza due to identified', na=False)) |
        ((o.Year == 2022) & o.Disease.str.contains('Monkeypox', na=False)))
info['records_pandemic_flag'] = int(pand.sum())
# flag records that come only from multi-country DONs (each of the record's DONs covers >=10 countries)
o['dlist'] = o.DONs.astype(str).str.replace(' ', '').str.split(',')
_size = o.explode('dlist').groupby('dlist').iso3.nunique()
o['multi_only'] = o.dlist.apply(lambda L: min(_size.get(x, 1) for x in L) >= 10)
o['multi_only5'] = o.dlist.apply(lambda L: min(_size.get(x, 1) for x in L) >= 5)
info['records_multicountry_only'] = int(o.multi_only.sum())

# ---- economies: WDI countries with a region (excludes aggregates) ----
wc = pd.read_csv(f'{raw}/WDICountry.csv')
wc = wc[wc.Region.notna()][['Country Code', 'Table Name', 'Region', 'Income Group']].rename(
    columns={'Country Code': 'iso3', 'Table Name': 'country', 'Region': 'wb_region', 'Income Group': 'income'})
iso = pd.read_csv(f'{raw}/isocodes.csv', sep=';')[['iso3', 'region', 'sub-region']].rename(columns={'region': 'un_region', 'sub-region': 'un_subregion'})
wc = wc.merge(iso, on='iso3', how='left')
info['economies'] = len(wc)
info['outbreak_records_outside_economies'] = int((~o.iso3.isin(wc.iso3)).sum())

YEARS = list(range(1996, 2026))
panel = pd.MultiIndex.from_product([wc.iso3, YEARS], names=['iso3', 'year']).to_frame(index=False)
def count(df, name):
    s = df.groupby(['iso3', 'Year']).size().rename(name).reset_index().rename(columns={'Year': 'year'})
    return s
panel = panel.merge(count(o, 'n_out'), how='left').merge(count(o[~pand], 'n_out_nopand'), how='left').merge(count(o[~o.multi_only], 'n_out_specific'), how='left').merge(count(o[~o.multi_only5], 'n_out_specific5'), how='left')
panel[['n_out', 'n_out_nopand', 'n_out_specific', 'n_out_specific5']] = panel[['n_out', 'n_out_nopand', 'n_out_specific', 'n_out_specific5']].fillna(0).astype(int)
panel = panel.merge(wc, on='iso3')
panel = panel.sort_values(['iso3', 'year']).reset_index(drop=True)
g = panel.groupby('iso3')

# ---- history features (known at end of year t) ----
import os
HIST_SRC = os.environ.get('HIST_SRC', 'n_out')
panel['any_t'] = (panel[HIST_SRC] > 0).astype(int)
panel['n_t'] = panel[HIST_SRC]
panel['any_past3'] = g.any_t.transform(lambda s: s.rolling(3, min_periods=1).sum())
panel['any_past10'] = g.any_t.transform(lambda s: s.rolling(10, min_periods=1).sum())
def years_since(s):
    out, last = [], None
    for i, v in enumerate(s.values):
        if v: last = i
        out.append(np.nan if last is None else i - last)
    return pd.Series(out, index=s.index)
panel['years_since'] = g.any_t.transform(years_since).fillna(30)   # never: set to 30 (> panel length)
# share of other countries in the same UN sub-region with an outbreak in year t
sub = panel.groupby(['un_subregion', 'year']).agg(sub_n=('any_t', 'size'), sub_any=('any_t', 'sum')).reset_index()
panel = panel.merge(sub, on=['un_subregion', 'year'], how='left')
panel['subregion_share_t'] = ((panel.sub_any - panel.any_t) / (panel.sub_n - 1)).where(panel.sub_n > 1)
glob = panel.groupby('year').any_t.sum().rename('global_count_t')
panel = panel.merge(glob, on='year')

# ---- WDI covariates ----
IND = {'NY.GDP.PCAP.KD': 'gdp_pc', 'SP.POP.TOTL': 'population', 'EN.POP.DNST': 'pop_density', 'SP.URB.TOTL.IN.ZS': 'urban_pct',
       'SH.XPD.CHEX.GD.ZS': 'health_exp_pct_gdp', 'SH.IMM.IDPT': 'dpt3_pct', 'SH.IMM.MEAS': 'measles_vacc_pct',
       'SH.H2O.BASW.ZS': 'water_basic_pct', 'SH.STA.BASS.ZS': 'sanitation_basic_pct', 'SH.DYN.MORT': 'u5_mortality',
       'ST.INT.ARVL': 'tourist_arrivals', 'IS.AIR.PSGR': 'air_passengers', 'AG.LND.FRST.ZS': 'forest_pct', 'AG.LND.AGRI.ZS': 'agri_land_pct'}
w = pd.read_csv(f'{raw}/WDICSV.csv', usecols=['Country Code', 'Indicator Code'] + [str(y) for y in range(1990, 2026)])
w = w[w['Indicator Code'].isin(IND) & w['Country Code'].isin(wc.iso3)]
w = w.melt(id_vars=['Country Code', 'Indicator Code'], var_name='year', value_name='v')
w['year'] = w.year.astype(int)
w = w.pivot_table(index=['Country Code', 'year'], columns='Indicator Code', values='v').rename(columns=IND).reset_index().rename(columns={'Country Code': 'iso3'})
full = pd.MultiIndex.from_product([wc.iso3, range(1990, 2026)], names=['iso3', 'year']).to_frame(index=False).merge(w, how='left')
full = full.sort_values(['iso3', 'year'])
cols = list(IND.values())
full[cols] = full.groupby('iso3')[cols].ffill(limit=5)        # carry last observed value forward up to 5 years
panel = panel.merge(full, on=['iso3', 'year'], how='left')

# ---- WGI governance estimates ----
wg = []
for d in ['va', 'pv', 'ge', 'rq', 'rl', 'cc']:
    x = pd.read_excel(f'{raw}/wgi2026.xlsx', sheet_name=d, usecols=['Economy (code)', 'Year', 'Governance estimate (approx. -2.5 to +2.5)'])
    x.columns = ['iso3', 'year', f'wgi_{d}']
    x[f'wgi_{d}'] = pd.to_numeric(x[f'wgi_{d}'], errors='coerce')
    wg.append(x.set_index(['iso3', 'year']))
wg = pd.concat(wg, axis=1).reset_index()
wfull = pd.MultiIndex.from_product([wc.iso3, range(1996, 2026)], names=['iso3', 'year']).to_frame(index=False).merge(wg, how='left').sort_values(['iso3', 'year'])
wcols = [c for c in wfull.columns if c.startswith('wgi_')]
wfull[wcols] = wfull.groupby('iso3')[wcols].ffill(limit=2)       # WGI biennial in 1996-2002
panel = panel.merge(wfull, on=['iso3', 'year'], how='left')

# ---- outcome: any outbreak in year t+1 ----
panel = panel.sort_values(['iso3', 'year'])
panel['y_next'] = (panel.groupby('iso3').n_out.shift(-1) > 0).astype(float).where(panel.groupby('iso3').year.shift(-1).notna())
panel['y_next_nopand'] = (panel.groupby('iso3').n_out_nopand.shift(-1) > 0).astype(float).where(panel.y_next.notna())
panel['y_next_specific'] = (panel.groupby('iso3').n_out_specific.shift(-1) > 0).astype(float).where(panel.y_next.notna())
panel['y_next_specific5'] = (panel.groupby('iso3').n_out_specific5.shift(-1) > 0).astype(float).where(panel.y_next.notna())
panel = panel[panel.y_next.notna()].copy()           # predictor years 1996-2024, outcome years 1997-2025
panel['outcome_year'] = panel.year + 1
for c in ['gdp_pc', 'population', 'pop_density', 'tourist_arrivals', 'air_passengers']:
    panel[f'log_{c}'] = np.log10(panel[c].clip(lower=0) + 1)
panel.to_csv(f'{out}/panel.csv', index=False)
info['events_specific'] = int(panel.y_next_specific.sum())
info['rows'] = len(panel); info['events'] = int(panel.y_next.sum())
info['missing_pct'] = {c: round(float(panel[c].isna().mean() * 100), 1) for c in cols + wcols}
json.dump(info, open(f'{out}/prep_info.json', 'w'), indent=1)
print(json.dumps(info, indent=1))
