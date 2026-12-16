"""Cross-check saved estimates, reproduce trajectories and challenge the numerical resolution."""
from experiment import (Problem,OUT,ROOT,ALL,scenarios,initial_share,compare,rt,last,OBS,np,pd,project,
                        validate,N2010,T,H,R,IT,ITH,ET,LT)
from bootstrap import summary,CHOICES
from calibration import negative_binomial_loss
from profiles import bounds

def main():
    f=pd.read_csv(OUT/"fits.csv")
    a=pd.read_csv(OUT/"summary.csv").set_index(["states","trial"])
    q=pd.read_csv(OUT/"predictions.csv").set_index(["states","trial","origin"]).sort_index()
    b=pd.read_csv(OUT/"bootstrap.csv")
    pf=pd.read_csv(OUT/"profiles.csv")
    old=pd.read_csv(ROOT/"data"/"previous_checks.csv")
    assert len(f)==273 and len(q)==234 and len(a)==39 and len(pf)==816
    for df in (b,f,pf):
        assert df.converged.all() and df.successful_starts.min()>=1
    for r in old.itertuples():
        x=a.loc[r.states,r.trial]
        np.testing.assert_allclose([x.beta_T,x.fit_pct,x.rolling_pct,x.extra],
                                   [r.beta_T,r.nrmse,r.error_pct,r.matched_median],rtol=5e-5)
    checks=[]
    for row in f.itertuples():
        s,t,n=row.states,row.trial,row.train_end-2010
        p=Problem(s,t,n)
        z=np.array([getattr(row,k) for k in p.keys])
        for key,x in p.fix.items(): np.testing.assert_allclose(x,getattr(row,key),atol=1e-12)
        assert len(p.names)==row.free_mean and row.free_mean+2==row.parameter_count
        e,x,ok=p.simulate(z)
        assert ok
        c,v=p.sim.inputs,z if s==10 else z[:-1]
        validate(e,x,p.sim.births)
        if s==10:assert not x[:,LT].any()
        if s!=12:assert not x[:,ET].any()
        if t in ("stock","stock_korea","flow","stocks","stocks_korea"):
            np.testing.assert_allclose(x[0,[IT,ITH]].sum(),N2010/c.tb_start,atol=1.e-7)
        score=negative_binomial_loss(OBS[:n],e[:,:2],np.array([row.phi_tb,row.phi_hiv])).sum()
        np.testing.assert_allclose(row.objective,score,atol=1.e-6)
        if n<15:
            yh=project(c,v,x[-1],last(n),years=1,elapsed=n)[0][0,:2]
            target=q.loc[s,t,row.train_end]
            assert target.target==row.train_end+1
            np.testing.assert_allclose(yh,[target.pred_tb,target.pred_hiv],rtol=1.e-8)
            np.testing.assert_allclose(target.norm2,np.mean(((yh-OBS[n])/OBS[:n].mean(axis=0))**2))
        else:
            r=a.loc[s,t]
            np.testing.assert_allclose(100*np.sqrt(q.loc[(s,t),:].norm2.mean()),r.rolling_pct)
            np.testing.assert_allclose(100*np.sqrt(np.mean(((e[:,:2]-OBS)/OBS.mean(axis=0))**2)),r.fit_pct)
            np.testing.assert_allclose(compare(c,v,x[-1])['extra'],r.extra,rtol=1.e-6,atol=1.e-6)
            np.testing.assert_allclose(rt(s,z),r.R_T35)
            p48=Problem(s,t,n,steps=48)
            e48,x48,ok=p48.simulate(z)
            assert ok
            fine=compare(c,v,x48[-1],steps=48)
            checks.append(dict(states=s,trial=t,max_relative_history=np.max(abs(e48[:,:2]/e[:,:2]-1)),
                         extra_24=r.extra,extra_48=fine['extra'],abs_diff=abs(fine['extra']-r.extra)))
    m=pd.DataFrame(checks)
    m.to_csv(OUT/"resolution.csv",index=False)
    assert m.abs_diff.max()<1 and m.max_relative_history.max()<.001
    assert pf.LR.min()>-.0001 and pf.groupby(["states","trial","parameter"]).LR.min().max()<.0001
    pd.testing.assert_frame_equal(bounds(pf),pd.read_csv(OUT/"support.csv"),check_exact=False,atol=1.e-5)
    assert b.groupby("replicate")["indices"].nunique().eq(1).all() and len(b.groupby(["states","trial"]))==len(CHOICES)
    assert b.groupby(["states","trial"]).size().eq(300).all()
    assert not b.duplicated(["replicate","states","trial"]).any()
    pd.testing.assert_frame_equal(summary(b),pd.read_csv(OUT/"bootstrap_summary.csv"),check_exact=False,atol=1.e-6)
    assert np.allclose(b.cum_B-b.cum_A,b.extra)
    print("Passed 5 earlier comparisons, 273 likelihood and balance checks, 234 one-year predictions, 39 projections, 816 profile records and 1800 bootstrap records.")
    print("Maximum absolute change in extra onsets at twice the resolution",m.abs_diff.max())
if __name__=="__main__":main()
