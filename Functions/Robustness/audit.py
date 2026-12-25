"""Independent balance and plausibility checks. No calibration against external comparators."""
from study import *
from model import *
from cases import options
from scipy.linalg import expm
from calibration import negative_binomial_loss
def df(s):return pd.read_csv(OUT/(s+'.csv'))
def hazard(c,z,t):
    return c.r0*(c.floor_fraction+(1-c.floor_fraction)*np.exp(-z[5]*t))

def cohort_rates(c,z,e,x,begin,lag=30,months=12):
    """Exclude the first 30 days and count subsequent person-time over the average follow-up.
    Linearly interpolate the recent and latent stocks to the actual starting time.
    Hazard is integrated by calendar year. These cohorts are illustrative proxies only.
    """
    # Three independent synthetic cohorts. Columns hold S, recent + latent,
    # and a long-term latent-only comparator. No new infections allowed in E or L.
    i=int(begin);f=begin-i
    pool=(1-f)*x[i,[ET,LT],NEG]+f*x[i+1,[ET,LT],NEG]
    q=pool[0]/pool.sum()
    u=np.array([[1,0,0],[0,q,0],[0,1-q,1],[0,0,0],[0,0,0]],float)
    mu=series(15)[1]
    neg=3208034.8/961206;pos=328648.7/95630
    start=begin+lag/365.25
    t=begin
    vals=[]
    for stop in [start,start+neg,start+pos]:
        while t<stop-1e-10:
            j=int(t+1.e-9)
            dt=min(1/months,stop-t,j+1-t)
            flow=e[j,27]; m=mu[j]; r=hazard(c,z,t+.5*dt);w=1/c.recent_years
            Q=np.array([[-flow-m,0,0,0,0],[flow,-w-m,0,0,0],[0,(1-c.early)*w,-r-m,0,0],
                        [0,c.early*w,r,0,0],[1.,1.,1.,0,0]])
            u=expm(Q*dt)@u;t+=dt
        if stop==start:u[3:]=0.
        elif stop==start+neg:vals.append(1.e5*u[3,0]/u[4,0])
        else:vals.extend(list(1.e5*u[3,1:]/u[4,1:]))
    return dict(negative=vals[0],untreated_positive=vals[1],remote_only=vals[2],recent_share=q)

def follow(c,z,e,x,group,begin):
    return cohort_rates(c,z,e,x,begin)[dict(S="negative",EL="untreated_positive",L="remote_only")[group]]

def index(c,z,t):
    # Local disease-free next-generation index with that year's rates frozen.
    _,mu,art=series(15)
    i=min(t,14);m=mu[i];md=c.mortality_d[min(i//5,2)]
    r=hazard(c,z,t)
    p=(c.early+(1-c.early)*r/(r+m))/(1.+m*c.recent_years)
    duration=1/(m+c.start*(1-c.fail_tb))
    if c.pre_days:
        k=365.25/c.pre_days
        duration=(c.pre_relative+k*duration)/(k+m)
    d=1/c.diagnosis_years;u=1/c.return_years;s=c.interruption
    # Undiagnosed, diagnosed before ART, treated, interrupted.
    M=np.array([[d+c.mortality_u,-d,0,0],[0,art[i]+md,-art[i],0],
                [0,0,s+md,-s],[0,0,-u,u+md]])
    ht=np.linalg.solve(M,[1.,1.,c.pressure_art,1.])[0]
    return dict(year=2011+t,activation=r,TB=z[0]*p*duration,HIV=z[2]*np.exp(-z[3]*t)*ht,
        weighted_years=duration,probability=p)

def transit(c,z):
    def probe(state,tag,delay):
        v=np.zeros((14,8));v[state,tag]=100.
        return flows(v,z[0],z[2],c.r0,0.,.006,5.,c.mortality_d[-1],replace(c,delayed=delay).params())
    a,h=probe(ET,ART,False);b,k=probe(ET,ART,True)
    assert a[FAST,ART]==b[PREH,ART]==h[0]==k[0]>0
    assert a[PREH,ART]==b[FAST,ART]==0
    for i,g in [(PREH,ART),(FAST,ART),(ITH,ART),(TTH,ART)]:
        np.testing.assert_allclose(probe(i,g,False)[0],probe(i,g,True)[0])
    a,h=probe(FAST,ART,True)
    assert a[TTH,ART]>0 and a[PREH,J]==100*c.interruption
    a,h=probe(PREH,ART,False)
    assert a[ITH,ART]>0 and a[TTH,ART]==0
    a,h=probe(ITH,J,False)
    assert a[TTH,J]>0 and a[ITH,ART]==100/c.return_years and h[1]==0
    a,h=probe(ET,U,False);b,k=probe(LT,U,True)
    assert np.isclose(h[8],100*(1-(1-c.early)**c.rapid_rr)/c.recent_years)
    assert np.isclose(k[9],100*c.risk*c.r0)
    assert probe(RT,NEG,False)[1][0]==0
    assert probe(TTH,AJ,True)[0][RT,AJ]>0
    assert len(STATE_NAMES)==11 and sum(map(len,ALLOWED))==48 and sum(map(len,INTERNAL))==57
    # Check population closure independently for each permissible starting position.
    for i,valid in enumerate(INTERNAL):
        for g in valid:
            a,f=probe(i,g,False)
            np.testing.assert_allclose(a.sum(),-f[3],atol=1e-8)
            assert (np.delete(a.ravel(),i*8+g)>=0).all()

def trajectory(c,z):
    e,x,ok=sim(c,z,series(15))
    assert ok
    validate(e,x,series(15)[0])
    a,b=paired(c,z,x[-1])
    st=np.concatenate([x,a[1],b[1]])
    np.testing.assert_allclose(st.sum(axis=(1,2)),clinical(st).sum(axis=(1,2)),atol=1.e-5)
    return e,x,a,b,st
def main():
    c,z=reference()
    transit(c,z)
    e,x,a,b,raw=trajectory(c,z)
    meta=df('stocks')[['arm','january']]
    detail=meta.copy()
    for i,n in enumerate((*STATE_NAMES,'pre_T','pre_TH','pre_fast')):
        for g in INTERNAL[i]:
            detail[n+'_'+TAGS[g]]=raw[:,i,g]
    detail.to_csv(OUT/'internal.csv',index=False)
    audit=meta.copy()
    audit['diagnosed']=diagnosed(raw)
    audit['undiagnosed']=raw[:,:,[U,AU]].sum(axis=(1,2))
    audit['on_ART']=on_art(raw)
    audit['interrupted']=raw[:,:,[J,AJ]].sum(axis=(1,2))
    audit['advanced_off_ART']=raw[:,:,[AU,AD,AJ]].sum(axis=(1,2))
    audit['ART_pct']=100*audit.on_ART/audit.diagnosed
    audit['all_untreated']=clinical(raw)[:,[IT,ITH]].sum(axis=(1,2))
    audit['before_recognition']=raw[:,[PRE,PREH,FAST]].sum(axis=(1,2))
    audit['all_treated']=raw[:,[TT,TTH]].sum(axis=(1,2))
    audit.to_csv(OUT/'care.csv',index=False)
    fit=df('fit').iloc[0]
    for name,val in comparison(a,b).items():np.testing.assert_allclose(fit[name],val,atol=1.e-6)
    np.testing.assert_allclose(rates(15,e),c.mortality_d,atol=2e-7)
    np.testing.assert_allclose(df('stocks')[list(STATE_NAMES)],clinical(raw).sum(axis=2))
    np.testing.assert_allclose(df('events')[list(REPORT_NAMES)],np.vstack([e,a[0],b[0]]),atol=1.e-7)
    cells=df('strata')
    assert len(cells)==48*len(raw) and cells['count'].min()>=0
    for state in STATE_NAMES:
        gg=cells[cells.state==state].groupby(['arm','january'],sort=False)['count'].sum()
        np.testing.assert_allclose(gg,df('stocks')[state])
    population=pd.read_csv(ROOT/'Data/resident_population.csv')
    population['model']=x.sum(axis=(1,2))
    population['diff_pct']=100*(population.model/population.year_end_registered_population-1)
    population.to_csv(OUT/'population.csv',index=False)
    boot=df('bootstrap')
    assert len(boot)==300 and boot.converged.all() and boot.replicate.is_unique
    vals=[]
    for w in boot[KEYS].to_numpy():
        *_,v=trajectory(c,w)
        vals.append(clinical(v).sum(axis=2))
    bb=np.quantile(vals,[.025,.5,.975],axis=0)
    records=[]
    for i,xx in meta.iterrows():
        for j,name in enumerate(STATE_NAMES):
            records.append(dict(arm=xx.arm,january=xx.january,state=name,point=clinical(raw)[i,j].sum(),
                                lo=bb[0,i,j],median=bb[1,i,j],hi=bb[2,i,j]))
    pd.DataFrame(records).to_csv(OUT/'stock_ranges.csv',index=False)
    pp=df('profile_ranges')
    assert len(pp)==8 and ((pp.lower<pp.estimate)&(pp.upper>pp.estimate)).all()
    assert not pp[['lower_bound','upper_bound']].any().any()
    assert df('profiles').converged.all()
    merged=pp.merge(df('bootstrap_ranges').rename(columns={'Unnamed: 0':'parameter'}),on='parameter')
    assert len(merged)==8
    merged.to_csv(OUT/'parameter_audit.csv',index=False)
    ats=options()
    cases=df('cases').set_index('test')
    assert len(cases)==len(ats) and cases.converged.all()
    summary=[];indices=[];annual=[];rates_ext=[]
    bycase=df('case_stocks')
    for t,v in cases.iterrows():
        cfg=replace(ats[t],mortality_d=(v.mu1,v.mu2,v.mu3))
        w=v[KEYS].to_numpy(float)
        h,y,u,d,full=trajectory(cfg,w)
        np.testing.assert_allclose(v.extra,comparison(u,d)['extra'],atol=1.e-6)
        sizes=v[['phi_tb','phi_hiv']].to_numpy(float)
        np.testing.assert_allclose(negative_binomial_loss(OBS,h[:,:2],sizes).sum(),v.objective,atol=1e-6,rtol=0)
        np.testing.assert_allclose(bycase[bycase.test==t][list(STATE_NAMES)],clinical(full).sum(axis=2))
        for tt in range(25):indices.append(dict(test=t,**index(cfg,w,tt)))
        for col,ww,xx in [('history',h,y),('A',u[0],u[1]),('B',d[0],d[1])]:
            for i,r in enumerate(ww):
                annual.append(dict(test=t,arm=col,year=(2011 if col=='history' else 2026)+i,
                 risk_pct=-100*np.expm1(-r[27]),infected_pct=200*r[31]/xx[i:i+2].sum(),
                 advanced_pct=100*r[33]/r[1],ART_pct=100*on_art(xx)[i+1]/diagnosed(xx)[i+1],
                 activation_cases=r[9],new_infections=r[10],rapid_cases=r[8],ART_onsets=r[6]))
        for start in [6.,6.5,7.5]:
            for g,target in [('S',9.8),('EL',121.4),('L',121.4)]:
                value=follow(cfg,w,h,y,g,start)
                rates_ext.append(dict(test=t,start=2011+start,group=g,model=value,screened=target))
        h2,y2,ok=sim(cfg,w,series(15),96)
        assert ok
        validate(h2,y2,series(15)[0])
        s2=comparison(*paired(cfg,w,y2[-1],96))
        residual=0.
        for events,stocks,born in [(h,y,series(15)[0]),(u[0],u[1],DATA['births'][-1]),(d[0],d[1],DATA['births'][-1])]:
            residual=max(residual,abs(np.diff(stocks.sum(axis=(1,2)))+events[:,3]-born).max())
        summary.append(dict(test=t,min_cell=full.min(),min_clinical=clinical(full).sum(axis=2).min(),
             pop_error=residual,max_fit_discrepancy=abs(h[:,:2]-h2[:,:2]).max(),extra_discrepancy=abs(s2['extra']-v.extra)))
    a=pd.DataFrame(summary)
    assert a.min_cell.min()>=0 and a.pop_error.max()<1e-5
    assert a.max_fit_discrepancy.max()<.1 and a.extra_discrepancy.max()<.001
    for n,r in [('checks',summary),('indices',indices),('indicators',annual),('screening',rates_ext)]:
        pd.DataFrame(r).to_csv(OUT/(n+'.csv'),index=False)
    assert len(df('lhs'))==2048 and len(df('sensitivity'))==87
    ro=df('rolling')
    assert ro.converged.all() and len(ro)==6*len(cases)
    for k,r in ro.groupby('test'):
        assert list(r.year)==list(range(2020,2026)) and (r.train_end+1==r.year).all()
        for i,row in enumerate(r.itertuples(),9):
            err=(((np.array([row.tb,row.hiv])-OBS[i])/OBS[:i].mean(axis=0))**2).mean()
            np.testing.assert_allclose(err,row.norm2)
        np.testing.assert_allclose(cases.loc[k,'rolling_pct'],100*np.sqrt(r.norm2.mean()))
    # Regression test against the independently archived Model11 revised.
    np.testing.assert_allclose(cases.loc['original',['beta_T','extra','fit_pct','rolling_pct']].to_numpy(float),
       [142.404544,64.658387,4.094675,5.946449],atol=.002,rtol=1.e-6)
    np.testing.assert_allclose(cases.loc['combined',KEYS].to_numpy(float),z,rtol=1e-5)
    pl=df('reactivation')
    assert pl.converged.all() and pl.is_reference.sum()==1 and pl.is_best.sum()==1
    np.testing.assert_allclose(pl.loc[pl.is_reference,'extra'].iloc[0],fit.extra,atol=.01)
    print('Passed',len(cases),'fits and',len(ro),'forecasts. Checked all cells, mass, treatment, resolution, estimates and interval calculations.')
    print(a.max(numeric_only=True))
    print('Max absolute population gap (%)',population.diff_pct.abs().max())
if __name__=='__main__':main()
