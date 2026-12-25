"""Check internal balances, held-out results and secondary outcomes after fitting."""
from study import *
from model import AH,flows,U,D,AD,AU,S,IH,TH,initial

def verify():
    c,z=reference()
    fit=pd.read_csv(OUT/'fit.csv').iloc[0]
    e,x,ok=Problem(c).simulate(z)
    assert ok and len(STATE_NAMES)==10 and sum(map(len,ALLOWED))==30
    validate(e,x,series(15)[0])
    a,b=paired(c,z,x[-1])
    for key,value in comparison(a,b).items():
        np.testing.assert_allclose(value,fit[key],atol=1.e-6)
    for tag,traj in [('history',x),('A',a[1]),('B',b[1])]:
        saved=pd.read_csv(OUT/'stocks.csv')
        np.testing.assert_allclose(traj.sum(axis=2),saved[saved.arm==tag][list(STATE_NAMES)],atol=1.e-6)
    assert np.isclose(fit.extra,fit.early+fit.late)
    assert np.isclose(fit.cum_B-fit.cum_A,fit.extra)
    assert np.isclose(x[0,[IT,TT,ITH,TTH]].sum(),fit.initial_active)
    assert np.isclose(c.treated,35627*184/365.25)
    np.testing.assert_allclose(rates(15,e),c.mortality_d,rtol=0,atol=2e-7)
    # Probe isolated transitions in an artificial population with all rates unchanged.
    def flux(st,delayed=False):
        return flows(st,z[0],z[2],c.r0,0.,.006,5.,c.mortality_d[-1],replace(c,delayed=delayed).params())
    st=np.zeros((10,6))
    st[TT,NEG]=st[IH,U]=st[RT,NEG]=100.
    g,h=flux(st)
    assert g[TTH,U]>0 and g[RT,U]>0 and np.isclose(g[TTH,U],h[22])
    st[:]=0
    st[TH,ART]=st[IT,NEG]=100.
    ga,ha=flux(st)
    gb,hb=flux(st,True)
    assert ha[0]==hb[0] and ha[0]>0 and ga[ITH,ART]==gb[TTH,ART]==0
    assert ga[TTH,ART]==gb[ITH,ART]==ha[0]
    st[:]=0
    st[ITH,ART]=100.
    np.testing.assert_allclose(flux(st)[0],flux(st,True)[0])
    st[:]=0
    st[TTH,AD]=100.
    assert flux(st)[0][RT,AD]>0
    st[:]=0
    st[RT,NEG]=st[IT,NEG]=100.
    assert flux(st)[1][10]==0 and flux(st)[1][0]==0
    checks=[]
    for v in [0.,1/9,.5]:
        u=replace(c,advance=v)
        f,q,ok=sim(u,z,series(15))
        assert ok
        validate(f,q,series(15)[0])
        checks.append(dict(advance=v,A_H_2025=q[-1,AH].sum(),advanced_off_ART_2025=q[-1,:,[AU,AD]].sum(),max_obs_change=np.abs(f[:,:2]-e[:,:2]).max(),
                           extra=comparison(*paired(u,z,q[-1]))['extra']))
    pd.DataFrame(checks).to_csv(OUT/'stage_check.csv',index=False)
    assert max(d['max_obs_change'] for d in checks)<1.e-6
    # Historical inputs are unchanged. Vary the ART wait for untreated episodes
    # in B alone, then in both arms. In A, NEW episodes on ART always bypass waiting.
    stats=[]
    for opt in [False,True]:
        for wait in [11.,22.,44.]:
            bb=forward(replace(c,delayed=True,delay_art=wait),z,x[-1])
            aa=forward(replace(c,delayed=False,delay_art=wait),z,x[-1]) if opt else a
            stats.append(dict(median_days=wait,existing_ART_wait_A=wait if opt else 22.,
                           existing_ART_wait_B=wait,**comparison(aa,bb)))
    pd.DataFrame(stats).to_csv(OUT/'projection_wait.csv',index=False)
    df=pd.read_csv(OUT/'assumptions.csv')
    allroll=pd.read_csv(OUT/'all_rolling.csv')
    assert len(allroll)==6*len(df)
    rc=pd.read_csv(OUT/'rolling.csv')
    for key,r in allroll.groupby('test'):
        assert list(r.year)==list(range(2020,2026)) and (r.train_end+1==r.year).all()
        assert r.converged.all()
        for i,row in enumerate(r.itertuples(),9):
            er=(((np.array([row.tb,row.hiv])-OBS[i])/OBS[:i].mean(axis=0))**2).mean()
            np.testing.assert_allclose(er,row.norm2)
        np.testing.assert_allclose(df.set_index('test').at[key,'rolling_pct'],100*np.sqrt(r.norm2.mean()))
    inv=pd.read_csv(ROOT/'Data/resident_population.csv')
    inv['model']=x.sum(axis=(1,2))
    inv['pct_difference']=100*(inv.model/inv.year_end_registered_population-1)
    inv.to_csv(OUT/'population.csv',index=False)
    print('Largest absolute population discrepancy (%)',inv.pct_difference.abs().max())
    print('Death MAE and MAPE (%)', (rc.death-rc.death_obs).abs().mean(),100*(rc.death/rc.death_obs-1).abs().mean())
    pl=pd.read_csv(OUT/'profile_ranges.csv')
    assert len(pl)==len(KEYS)+2 and ((pl.lower<=pl.estimate+1.e-8)&(pl.upper>=pl.estimate-1.e-8)).all()
    boot=pd.read_csv(OUT/'bootstrap.csv')
    assert boot.converged.all() and len(boot)==300
    np.testing.assert_allclose(boot.cum_B-boot.cum_A,boot.extra)
    assert len(pd.read_csv(OUT/'sensitivity.csv'))==66
    res=pd.read_csv(OUT/'resolution.csv')
    assert res.max_annual_gap.max()<.01 and np.ptp(res.extra)<.0001
    assert set(pl.parameter)==set(KEYS+['phi_hiv','phi_tb'])
    np.testing.assert_allclose(df.loc[df.test=='reference','extra'],fit.extra,atol=1.e-5)
    print('Verified 30 groups, 10 stocks, no prevention state, population and flow balances, treatment routing, profile and bootstrap summaries.')
    print('Reference and alternatives:',len(df),'Rolling refits:',len(allroll))
if __name__=='__main__':verify()
