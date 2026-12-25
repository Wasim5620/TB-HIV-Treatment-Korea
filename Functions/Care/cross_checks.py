"""Confirm the refitted trajectories and calculate the released screening comparison."""
from run_care import *
def confirm(root,out):
    import model as m,study as s,audit as a
    data=pd.read_csv(out/'fits.csv')
    rows=[]
    for _,v in data.iterrows():
        cfg=replace(m.Inputs(),calendar_mortality=bool(v.calendar_mortality),pre_days=v.pre_days,pre_relative=v.weight,
             rapid_rr=v.multiplier_early,risk=v.multiplier_late,interruption=v.interrupt,return_years=v.return_years,
             advanced_fraction=.4 if v['case'].startswith('combined') else 0.,r0=v.r0,floor_fraction=v.reactivation_floor_fraction,
             mortality_d=(v.mu1,v.mu2,v.mu3))
        z=v[m.KEYS].to_numpy(float)
        e,x,ok=m.sim(cfg,z,s.series(15))
        assert ok
        m.validate(e,x,s.series(15)[0])
        p,q=s.paired(cfg,z,x[-1])
        np.testing.assert_allclose(s.comparison(p,q)['extra'],v.extra,atol=1e-6,rtol=1e-7)
        for when in (6.,6.5,7.5):
            checks=a.cohort_rates(cfg,z,e,x,when)
            idx=a.index(cfg,z,24)
            rows.append(dict(case=v['case'],screen_start=2011+when,extra=v.extra,**checks,
                  TB_index_2035=idx['TB'],HIV_index_2035=idx['HIV'],HIV_pct_of_first=100*e[:12,2].sum()/e[:12,0].sum(),
                  HIV_onsets_2011_22=e[:12,2].sum(),HIV_diagnosed_2025=m.diagnosed(x)[-1]))
    frame=pd.DataFrame(rows)
    frame.to_csv(out/'cross_checks.csv',index=False)
    print(frame.query("screen_start==2017 and case in ['reference','steady_175','care_175','steady_240','care_240','combined_dated']").round(4).to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=HERE.parents[1]/'BioRelease')
    parser.add_argument('--out',type=Path,default=HERE/'Results')
    args=parser.parse_args()
    if not __debug__:raise ValueError('Do not disable assertions')
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        tmp=Path(temp)
        stage(args.root.resolve(),tmp)
        for name in ['audit.py','cases.py']:
            shutil.copyfile(args.root/'Functions'/'Robustness'/name,tmp/name)
        confirm(args.root.resolve(),args.out.resolve())

