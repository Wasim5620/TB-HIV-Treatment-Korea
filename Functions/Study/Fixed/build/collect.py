"""Collect exact OAT and PRCC results with input and outcome definitions in one CSV."""
import csv,json,math
from pathlib import Path
here=Path(__file__).resolve().parent
out=here.parent/'Deliverables'/'Fixed_Models_OAT_PRCC.csv'
src=here.parent/'Sensitivity'
names=dict(beta_T='TB transmission coefficient',initial_untreated_tb_fraction='Initial untreated fraction among HIV-negative active cases',hiv_beta_0='Initial HIV transmission coefficient',hiv_pressure_decay='HIV transmission decline rate',undiagnosed_hiv_0='Initially undiagnosed HIV cases',reactivation_decay='Reactivation decline rate',rapid_fraction='Early progression probability',initial_latent_fraction='Initial infected share',reactivation='Initial reactivation rate',relative_tb_risk='TB risk multiplier with HIV off ART', art_risk_ratio='TB risk ratio on ART versus off ART',tb_start='TB treatment start rate without HIV',joint_tb_start='TB treatment start rate with HIV off ART',recovered_tb_0='Initial recovered population',delay_days='Median on-ART TB wait in days',recent_years='Mean recent infection duration in years',recent_initial_scale='Initial recent infection multiplier')
labels={'tb35':'2035 TB onsets per 100000 under immediate care','hiv35':'2035 HIV diagnoses under immediate care','extra':'2026-2035 TB onsets delayed minus immediate'}
rows=[]
for source,group in [('fit','Fitted parameters'),('assumptions','Fixed assumptions')]:
    d=json.loads((src/(source+'.json')).read_text(encoding='utf-8'))
    for v in d['prcc']:
        m,k,o=v['model'],v['parameter'],v['outcome']
        a,b=sorted([q for q in d['oat'] if (q['model'],q['parameter'],q['outcome'])==(m,k,o)],key=lambda q:q['factor'])
        assert a['factor']==.9 and b['factor']==1.1 and v['n_flat']+v['n_increasing']+v['n_decreasing']+v['n_reversal']==9
        assert abs(v['prcc'])<=1
        for q in [a,b]:assert math.isclose(q['change_pct'],100*(q['value']/q['base_value']-1),abs_tol=1e-8)
        rows.append(dict(compartments=m.split('-')[0],trial=m.split('-')[1],reference_restriction={'free':'No extra restriction','korea':'Initial reactivation 0.00175/year','stock':'Initial untreated TB proxy','stock_korea':'Initial reactivation and TB proxy'}[m.split('-')[1]],input_group=group,input_name=names[k],input_code=k,outcome=labels[o],base_input=a['base_input'],input_minus10=a['trial_input'],input_plus10=b['trial_input'],base_outcome=a['base_value'],outcome_minus10=a['value'],outcome_plus10=b['value'],OAT_minus10_percent=a['change_pct'],OAT_plus10_percent=b['change_pct'],PRCC=v['prcc'],direction_warning=v['warning'],batch_sign_change=v['batch_sign_flip'],batch_min=v['minimum_batch'],batch_max=v['maximum_batch'],reversal_sweeps=v['n_reversal'],increasing_sweeps=v['n_increasing'],decreasing_sweeps=v['n_decreasing'],flat_sweeps=v['n_flat'],historical_NRMSE_minus10_percent=a['nrmse'],historical_NRMSE_plus10_percent=b['nrmse'],PRCC_draws_per_group=2048,perturbation_start=2026 if k=='delay_days' else 2011,reference_median_ART_delay_days=22,refit=False))
assert len(rows)==306 and len({(x['compartments'],x['trial'],x['input_code'],x['outcome']) for x in rows})==306
rows.sort(key=lambda r:(r['compartments'],r['trial'],r['input_group'],r['input_name'],r['outcome']))
with out.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(len(rows),'results')


import pandas as pd,numpy as np
R=here.parents[2]/'Model/Results'
def read(n):return pd.read_csv(R/(n+'.csv'))
def rec(df):return json.loads(df.to_json(orient='records',double_precision=13))
s=read('summary')
pred=read('predictions')
pro=read('profiles')
fits=read('fits')
idx=pd.read_csv(here.parent/'indices/annual.csv')
hist=pd.read_csv(src/'histories.csv')
prof=pro[(pro.states==12)&(pro.trial=='free')&(pro.parameter=='r0')]
picks=prof[np.isclose(prof.target,.00140)|np.isclose(prof.target,.00175)|np.isclose(prof.target,.00210)].sort_values('target')
assert len(picks)==3
for g in ['fit','assumptions']:
    for key in hist.model.unique():
        a=pd.read_csv(src/(g+'_draws_'+key+'.csv'))
        assert len(a)==2048 and len(a.groupby('batch'))==4
        assert np.isfinite(a.to_numpy()).all()
        np.testing.assert_allclose(a.B-a.A,a.extra,atol=1e-6)
    check=pd.read_csv(src/(g+'_mesh.csv'))
    assert max(abs(check.gap_pct_of_baseline))<1e-5
assert (hist.groupby('model').size()==15).all()
assert len(s)==39 and len(idx)==975 and len(pred)==234 and len(pro)==816 and len(fits)==273
bs=read('bootstrap')
for model in (11,12):
    un=bs[(bs.states==model)&(bs.trial=='free')]
    print(model,len(un),'Spearman',un.beta_T.rank().corr(un.r0.rank()))
w=pred[(pred.states==12)&(pred.trial.isin(['free','korea']))].pivot(index='target',columns='trial',values='norm2')
print('forecast wins',int((w.korea<w.free).sum()))
print(s[(s.states==12)&s.trial.isin(['korea','free','prior','flat_korea','constant'])][['trial','rolling_pct','fit_pct','extra','R_T35','tb_bias','tb_roll_rmse']].round(4).to_string(index=False))
print('stock dynamics',s[s.trial.eq('korea')][['states','initial_untreated_tb_fraction','reactivation_decay']].to_string(index=False))
print('conditional diagnostics')
for g in ['fit','assumptions']:
    d=pd.read_csv(src/(g+'_prcc.csv'))
    print(g,d.loc[(d.model=='12-korea')&(d.outcome=='extra')&(d.warning | d.batch_sign_flip),'parameter'].tolist())
print('years kept',idx[idx.trial.eq('korea')&idx.states.eq(12)&idx.year.isin([2011,2025,2035])].to_string(index=False))
