import json, sys, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
P = pd.read_csv('out_primary/panel.csv'); lab = json.load(open('figs/labels.json'))
src = {'gdp_pc':'NY.GDP.PCAP.KD','population':'SP.POP.TOTL','pop_density':'EN.POP.DNST','urban_pct':'SP.URB.TOTL.IN.ZS',
 'health_exp_pct_gdp':'SH.XPD.CHEX.GD.ZS','dpt3_pct':'SH.IMM.IDPT','measles_vacc_pct':'SH.IMM.MEAS','water_basic_pct':'SH.H2O.BASW.ZS',
 'sanitation_basic_pct':'SH.STA.BASS.ZS','u5_mortality':'SH.DYN.MORT','tourist_arrivals':'ST.INT.ARVL','air_passengers':'IS.AIR.PSGR',
 'forest_pct':'AG.LND.FRST.ZS','agri_land_pct':'AG.LND.AGRI.ZS'}
hist = [('any_t','Country-specific report in year t (0/1)'),('n_t','Number of country-specific reports in year t'),
 ('any_past3','Years with a report in years t-2 to t (0-3)'),('any_past10','Years with a report in years t-9 to t (0-10)'),
 ('years_since','Years since last report (30 if none)'),('subregion_share_t','Share of other countries in the UN subregion with a report in year t'),
 ('global_count_t','Number of countries worldwide with a report in year t')]
wdi = [('log_gdp_pc','gdp_pc','GDP per capita, constant 2015 US$','natural log'),('log_population','population','Total population','natural log'),
 ('log_pop_density','pop_density','Population density, people per km2','natural log'),('urban_pct','urban_pct','Urban population, % of total','none'),
 ('health_exp_pct_gdp','health_exp_pct_gdp','Current health expenditure, % of GDP','none'),('dpt3_pct','dpt3_pct','DTP3 immunisation, % of children 12-23 months','none'),
 ('measles_vacc_pct','measles_vacc_pct','Measles immunisation, % of children 12-23 months','none'),('water_basic_pct','water_basic_pct','At least basic drinking water services, % of population','none'),
 ('sanitation_basic_pct','sanitation_basic_pct','At least basic sanitation services, % of population','none'),('u5_mortality','u5_mortality','Under-5 mortality per 1,000 live births','none'),
 ('log_tourist_arrivals','tourist_arrivals','International tourism arrivals','natural log'),('log_air_passengers','air_passengers','Air transport passengers carried','natural log'),
 ('forest_pct','forest_pct','Forest area, % of land area','none'),('agri_land_pct','agri_land_pct','Agricultural land, % of land area','none')]
wgi = [('wgi_va','Voice and accountability'),('wgi_pv','Political stability and absence of violence/terrorism'),('wgi_ge','Government effectiveness'),
 ('wgi_rq','Regulatory quality'),('wgi_rl','Rule of law'),('wgi_cc','Control of corruption')]
test = P.outcome_year >= 2018
def miss(c): return round(100*P[c].isna().mean(),1), round(100*P.loc[test,c].isna().mean(),1)
rows=[]
for c,d in hist: rows.append(['Outbreak history',c,lab.get(c,c),d,'Global outbreak dataset (WHO Disease Outbreak News)','none',*miss(c)])
for c,raw,d,tr in wdi: rows.append(['Socioeconomic and health system (WDI)',c,lab.get(c,c),d,'World Development Indicators '+src[raw],tr+'; carried forward up to 5 years',*miss(c)])
for c,d in wgi: rows.append(['Governance (WGI)',c,lab.get(c,c),d+' (estimate, approx. -2.5 to +2.5)','Worldwide Governance Indicators 2026','none; carried forward up to 2 years',*miss(c)])
S={}
S['S1 Predictors']=(['Group','Variable','Label','Definition','Source (indicator code)','Transformation','Missing, all years (%)','Missing, test set 2018-2025 (%)'],rows)
hp={'History only':'Logistic regression, L2, on any_t, any_past3, any_past10, years_since; grid C in {0.01, 0.1, 1}',
 'Penalised logistic regression':'L2 logistic regression, standardised predictors plus missingness indicators; grid C in {0.003, 0.01, 0.03, 0.1, 0.3, 1}',
 'Random forest':'400 trees; median imputation plus missingness indicators; grid max_depth {6, 12}, min_samples_leaf {5, 20}, max_features {sqrt, 0.4}',
 'XGBoost':'300 trees, subsample 0.8, colsample_bytree 0.8; native missing-value handling; grid max_depth {2, 4}, learning_rate {0.03, 0.1}, min_child_weight {1, 10}'}
for o,d in [('primary','out_primary'),('all','out_all')]:
    t=json.load(open(d+'/temporal.json'))
    if o=='primary':
        S['S2 Hyperparameters']=(['Model','Specification and search space (5-fold country-grouped cross-validation, scored by average precision)','Selected (primary outcome)','Selected (all reports)'],
          [[m,hp[m],json.dumps(t['tuned'][m]).replace('m__',''),json.dumps(json.load(open('out_all/temporal.json'))['tuned'][m]).replace('m__','')] for m in hp])
H=['Outcome','Model','Period','n','Events','Prevalence','AUROC','AUROC 95% CI low','AUROC 95% CI high','AUPRC','AUPRC 95% CI low','AUPRC 95% CI high','Brier','Calibration intercept','Calibration slope','Mean predicted']
rr=[]
for o,d in [('Country-specific reports (primary)','out_primary'),('All reports (secondary)','out_all')]:
    t=json.load(open(d+'/temporal.json'))['results']
    for m,v in t.items():
        for per,x in [('2018-2025',v)]+[(p,v[p]) for p in ('2018-2021','2022-2025') if p in v]:
            ci=lambda k,i: (x.get(k+'_ci') or [None,None])[i]
            rr.append([o,m,per,x['n'],x['events'],x['prevalence'],x['auroc'],ci('auroc',0),ci('auroc',1),x['auprc'],ci('auprc',0),ci('auprc',1),x['brier'],x['cal_intercept'],x['cal_slope'],x['mean_pred']])
S['S3 Temporal validation']=(H,rr)
df=json.load(open('out_primary/diffs.json')); dr=[]
def walk(pref,o):
    if isinstance(o,dict):
        for k,v in o.items(): walk(pref+[k],v)
    else: dr.append([' / '.join(pref[:-1]),pref[-1],o if not isinstance(o,list) else ', '.join(f'{z:.4f}' for z in o)])
walk([],df); S['S4 Paired differences']=(['Comparison','Statistic','Value'],dr)
for nm,f in [('S5 Rolling origin','rolling.csv'),('S6 Leave-one-region-out','leave_region_out.csv')]:
    a=pd.concat([pd.read_csv(f'out_primary/{f}').assign(outcome='Country-specific reports (primary)'),pd.read_csv(f'out_all/{f}').assign(outcome='All reports (secondary)')])
    a=a[['outcome']+[c for c in a.columns if c!='outcome']]
    S[nm]=(list(a.columns),a.values.tolist())
s=json.load(open('out_primary/sensitivity.json')); sr=[]
for an,ms in s.items():
    for m,x in ms.items(): sr.append([an,m,x['n'],x['events'],x['prevalence'],x['auroc'],x['auprc'],x['brier'],x['cal_intercept'],x['cal_slope']])
S['S7 Sensitivity analyses']=(['Analysis','Model','n','Events','Prevalence','AUROC','AUPRC','Brier','Calibration intercept','Calibration slope'],sr)
sh=json.load(open('out_primary/shap.json'))
grp={c:'Outbreak history' for c,_ in hist}|{c[0]:'WDI' for c in wdi}|{c:'WGI' for c,_ in wgi}
srr=[[k,lab.get(k,k),grp.get(k,'Missingness indicator'),v,sh['direction'].get(k)] for k,v in sorted(sh['importance'].items(),key=lambda z:-z[1])]
srr+=[[],['Group importance (sum of mean |SHAP|)']]+[[g,'', '',v] for g,v in sh['group_importance'].items()]
srr+=[[],['Base value (log-odds)','','',sh['base_value']],['Stability: median Spearman rho across 5 country-bootstrap refits','','',sh['stability_rho_median']],['Stability: range','','',', '.join(f'{z:.2f}' for z in sh['stability_rho_range'])]]
S['S8 SHAP']=(['Variable','Label','Group','Mean |SHAP| (log-odds)','Direction: correlation of value with SHAP'],srr)
wb=Workbook(); ws=wb.active; ws.title='README'
info=['Additional file 2. Supplementary tables',
'Explainable machine learning to predict country-level notification of infectious disease outbreaks: a global analysis of WHO Disease Outbreak News, 1996-2025',
'Charles Kiwalabye, Department of Computing, Victoria University, Kampala, Uganda',
'','Unit of analysis: country-year (217 economies). Predictors measured in year t; outcome = at least one report in year t + 1.',
'Primary outcome: country-specific report (records derived only from reports covering 10 or more countries excluded). Secondary: any report.',
'Development: outcome years 1997-2017. Temporal test: outcome years 2018-2025. CIs: 1,000 bootstrap resamples of countries.','',
'Sheets:']+[f'  {k}' for k in S]
for i,l in enumerate(info,1): ws.cell(i,1,l).font=Font(name='Arial',bold=(i==1),size=12 if i==1 else 10)
ws.column_dimensions['A'].width=120
hf=PatternFill('solid',start_color='D9E2F3'); thin=Side(style='thin',color='999999')
for nm,(h,rows) in S.items():
    w=wb.create_sheet(nm[:31]); w.append(h)
    for c in w[1]: c.font=Font(name='Arial',bold=True,size=10); c.fill=hf; c.alignment=Alignment(wrap_text=True,vertical='top'); c.border=Border(bottom=thin)
    for r in rows:
        w.append([None if (isinstance(x,float) and x!=x) else x for x in r])
    for row in w.iter_rows(min_row=2):
        for c in row:
            c.font=Font(name='Arial',size=10)
            if isinstance(c.value,float): c.number_format='0.000'
    for i,_ in enumerate(h,1):
        L=max(len(str(w.cell(r,i).value or '')) for r in range(1,min(w.max_row,60)+1))
        w.column_dimensions[get_column_letter(i)].width=min(max(10,L+2),60)
    w.freeze_panes='A2'
wb.save('Additional_file_2_Supplementary_tables.xlsx'); print({k:len(v[1]) for k,v in S.items()})
