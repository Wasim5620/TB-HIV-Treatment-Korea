"""Selection, masking and influence checks. Run after tradeoff.py with the same release argument."""
from tradeoff import a,ROOT,OUT,HERE,screen,fit,predict,target,np,pd,work,json,sv,nv,hashlib,sys

def audit():
    df=pd.read_csv(OUT/'comparison.csv').set_index('setting')
    train=pd.read_csv(OUT/'fits.csv')
    pred=pd.read_csv(OUT/'predictions.csv')
    fits=train.loc[(train.means==5)&(train.train_end==2021)].set_index('setting')
    assert len(fits)==11 and len(train)==84 and len(pred)==120
    assert train.boundary_parameters.astype('string').fillna('').str.strip().eq('').all()
    assert ((pred.target_year>pred.train_end)&((pred.design!='rolling')|(pred.target_year==pred.train_end+1))).all()
    assert (fits.negative>0).all() and (fits.untreated_positive>0).all()
    # All selection rules refer to the 2011–2021 fitting window only.
    # No forecast loss and no full-series fitted value is used to choose a setting.
    score=np.log(fits[['negative','untreated_positive']].to_numpy()/target)**2
    extra=fits[['objective','fit_pct','screen_score']].copy()
    for w in [.25,.75]:
        extra[f'screen_neg_weight_{w}']=np.sqrt(score@np.array([w,1.-w]))
    extra['screen_poisson_weights']=np.sqrt(score@np.array([314,399])/713.)
    extra['screen_negative_only']=np.sqrt(score[:,0])
    extra['screen_positive_only']=np.sqrt(score[:,1])
    selectors=extra.idxmin().to_dict()
    selectors.update(literature='five_1750',candidate='five_2400')
    compare=[]
    for criterion,chosen in selectors.items():
        rec=df.loc[chosen]
        compare.append(dict(criterion=criterion,setting=chosen,r0=rec.r0,train_to=2021,
            train_fit_pct=rec.fit_pct_2021,train_nll=rec.objective_2021,train_neg=rec.negative_2021,
            train_pos=rec.untreated_positive_2021,train_screen_score=rec.screen_score_2021,
            rolling_2022_25=rec.rolling4_pct,fixed_2022_25=rec.fixed4_pct,rolling_2025=rec.rolling1_pct,
            rolling_2022_25_tb=rec.rolling4_tb_pct,rolling_2022_25_hiv=rec.rolling4_hiv_pct,
            refit_extra=rec.extra,refit_beta=rec.beta_T))
    choices=pd.DataFrame(compare)
    choices.to_csv(OUT/'selection.csv',index=False)
    print(choices.round(5).to_string(index=False),flush=True)
    dynamic=[]
    for last in range(2021,2025):
        histories=train[(train.means==5)&(train.train_end==last)].set_index('setting')
        qs=pred[(pred.design=='rolling')&(pred.train_end==last)&(pred.means==5)].set_index('setting')
        for key in ['objective','screen_score']:
            selected=histories[key].idxmin()
            row=qs.loc[selected].to_dict()
            row.update(setting=selected,criterion=key,train_value=histories.loc[selected,key],
                       one_year_pct=100*np.sqrt(row['loss']))
            dynamic.append(row)
    pd.DataFrame(dynamic).to_csv(OUT/'annual_selection.csv',index=False)
    # Check the influence of one observed year on the score without reusing its forecast error for selection.
    influence=[]
    for design in ['rolling','fixed_2021']:
        k=pred[(pred.target_year>=2022)&(pred.design==design)].pivot(index='target_year',columns='setting',values='loss')
        for year in [None,2022,2023,2024,2025]:
            q=k if year is None else k.drop(index=year)
            vals=(100*np.sqrt(q.mean(axis=0))).to_dict()
            national=vals[selectors['objective']];screening=vals[selectors['screen_score']]
            influence.append(dict(design=design,omitted=year or 'none',national_pct=national,
                                  screening_pct=screening,delta_pp=screening-national,
                                  candidate_pct=vals['five_2400'],candidate_minus_national=vals['five_2400']-national))
    pd.DataFrame(influence).to_csv(OUT/'influence.csv',index=False)
    # Verify that forecasts, screening comparisons and mortality re-estimation are invariant
    # to removing all observations later than the training cutoff, including mortality exposures.
    replay=[]
    checks=[(x,11) for x in dict.fromkeys([selectors['objective'],selectors['screen_score'],'five_2400'])]
    checks += [('five_2400',9),('five_2400',14)]
    for row in dynamic:
        entry=(row['setting'],int(row['train_end']-2010))
        if entry not in checks:checks.append(entry)
    originals={k:getattr(a,k) for k in ['OBS','PY','Y','DATA']}
    for label,n in checks:
        cutoff=2010+n
        for k,v in originals.items():setattr(a,k,v[:n].copy())
        base=train[(train.setting==label)&(train.train_end==cutoff)].iloc[0]
        c,f,z,e,x=fit(df.loc[label,'r0'],True,n)
        k=4 if n==11 else 1
        pp=predict(c,z,x,n,k)
        kind='fixed_2021' if n==11 else 'rolling'
        q=pred[(pred.setting==label)&(pred.train_end==cutoff)&(pred.design==kind)]
        delta=abs(pp-q[['tb','hiv']].to_numpy()).max()
        dp=abs(z-base[a.KEYS].to_numpy(float)).max()
        dm=abs(np.array(c.mortality_d)-base[['mu1','mu2','mu3']].to_numpy(float)).max()
        ds=0.
        if n>=11:
            screen_est=screen(c,z,e,x,n)
            ds=max(abs(screen_est[name]-base[name]) for name in screen_est)
        assert delta<1.e-6 and dp<1.e-6 and ds<1.e-6 and dm<1.e-9,(label,n,delta,dp,dm,ds)
        replay.append(dict(setting=label,train_end=cutoff,years_predicted=k,parameter_max_change=dp,
                           mortality_max_change=dm,prediction_max_change=delta,
                           screening_max_change=ds if n>=11 else None))
        for key,v in originals.items():setattr(a,key,v)
    pd.DataFrame(replay).to_csv(OUT/'masking.csv',index=False)
    print('Truncated-data replays passed.',flush=True)
    inputs=['Functions/Model11/'+f for f in ['study.py','model.py','calibration.py']]+[
             'Data/Model11/observations.csv','Data/Robustness/comparators.csv',
             'Results/Model11/assumptions.csv','Results/Assessment/screening_check.csv']
    prov=dict(source_commit='07531d2b10f3791e016393b8f181d5c815186839',
        sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in inputs},
        versions=dict(python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,scipy=sv,numba=nv),
        target_rates_per_100000=target.tolist())
    (OUT/'provenance.json').write_text(json.dumps(prov,indent=2),encoding='utf8')
if __name__=='__main__':
    try:audit()
    finally:work.cleanup()
