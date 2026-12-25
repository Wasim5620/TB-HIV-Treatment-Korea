"""Care sensitivity check. Source operations on private temporary copies only."""
import argparse,sys,shutil,hashlib,tempfile,os
from pathlib import Path
from dataclasses import asdict,replace
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
# Annual all-cause death among treated drug-susceptible patients. The calendar
# profile below is a proxy for annual exit fractions without HIV.
N=[45247,42065,37648,35715,32102,30952,28637,26794,24015,19948,18429,None,18715,17228]
D=[2607,2840,2769,3211,3221,3433,3301,3348,3189,2944,2825,None,3126,2816]
# 2022 calculated from 2023's published 16.7% minus its reported -0.2 percentage point change.
DS=[d/n if n else .169 for d,n in zip(D,N)]
A_CLAIMS={2017:90.8,2018:93.4,2019:94.7,2020:94.7,2021:95.5}

def stage(root,tmp):
    for name in ['model.py','calibration.py','study.py','external.py']:
        shutil.copyfile(root/'Functions'/'Robustness'/name,tmp/name)
    shutil.copytree(root/'Data'/'Robustness',tmp/'Data')
    f=tmp/'model.py'
    txt=f.read_text(encoding='utf8')
    def subst(a,b,n=1):
        nonlocal txt
        if txt.count(a)!=n:raise ValueError('Version mismatch: '+a)
        txt=txt.replace(a,b)
    subst('    death_tb:float=.058','    calendar_mortality:bool=False\n    death_tb:float=.058')
    subst('a,b,c,d,pars)','a,b,c,d,pars[i])',4)
    subst('    return integrate(x,float(z[0])',"""    pars=np.tile(c.params(),(years,1))
    if c.calendar_mortality:
        table=np.array("""+repr(DS)+""")
        # The history ends in 2025, so from 2025 onward keep 2024 fixed.
        # Rolling forecasts carry forward the last training-year fraction.
        final=min(len(table)-1,elapsed-1) if elapsed else len(table)-1
        pars[:,10]=table[np.minimum(elapsed+np.arange(years),final)]
    return integrate(x,float(z[0])""")
    subst('births,mu,art,md,c.params(),steps)','births,mu,art,md,pars,steps)')
    f.write_text(txt,encoding='utf8')
    sys.path.insert(0,str(tmp))

def run(root,out):
    import model as m,study as s
    out.mkdir(exist_ok=True,parents=True)
    init=m.Inputs()
    book=[]; annual=[]; detail=[]; roll=[]
    def test(label,c,steady,rolling):
        duration=c.pre_days+365.25/c.start
        steady_share=duration/(duration+c.tb_days)
        fix={'initial_untreated_tb_fraction':steady_share} if steady else None
        cfg,f,z,e,x=s.fit_eras(c,fix=fix)
        a,b=s.paired(cfg,z,x[-1])
        diff=s.comparison(a,b)
        if label in ('reference','combined_release'):
            item=pd.read_csv(root/'Results'/'Robustness'/'cases.csv').set_index('test').loc['original' if label=='reference' else 'combined']
            np.testing.assert_allclose([f['fit_pct'],diff['extra'],f['beta_T']],[item[k] for k in ['fit_pct','extra','beta_T']],rtol=2e-5)
        # The integration check uses the fitted parameters without a second optimization.
        e2,x2,ok=m.sim(cfg,z,s.series(15),steps=48)
        assert ok
        m.validate(e2,x2,s.series(15)[0])
        d2=s.comparison(*s.paired(cfg,z,x2[-1],steps=48))
        assert abs(diff['extra']-d2['extra'])<.01
        rows=[]
        for arm,start,ev,st in [('history',2011,e,x),('A',2026,*a[:2]),('B',2026,*b[:2])]:
            cl=m.clinical(st)
            pre=st[:,[m.PRE,m.PREH,m.FAST]].sum(axis=(1,2))
            post=st[:,[m.IT,m.ITH]].sum(axis=(1,2))
            U=cl[:,[m.IT,m.ITH]].sum(axis=(1,2))
            np.testing.assert_allclose(pre+post,U,atol=1e-7)
            treated=cl[:,[m.TT,m.TTH]].sum(axis=(1,2))
            dx=m.diagnosed(st);art=m.on_art(st)
            for j in range(len(st)):
                detail.append(dict(case=label,arm=arm,january=start+j,before_recognition=pre[j],after_recognition_wait=post[j],untreated=U[j],
                       receiving_treatment=treated[j],active=U[j]+treated[j],diagnosed=dx[j],on_art=art[j],ART_pct=100*art[j]/dx[j],
                       on_gap=st[j,:,[m.J,m.AJ]].sum(),**dict(zip(m.STATE_NAMES,cl[j].sum(axis=1)))))
            for j,y in enumerate(range(start,start+len(ev))):
                event=dict(zip(m.REPORT_NAMES,ev[j]))
                dt=DS[min(y-2011,13)] if cfg.calendar_mortality else cfg.death_tb
                exits=event['TB_exits']
                death=event['care_deaths']
                exp_death=event['hiv_negative_care_deaths']
                joint_exits=(death-exp_death)/cfg.death_joint
                np.testing.assert_allclose(exp_death,dt*(exits-joint_exits),atol=1e-6)
                pct=100*death/exits
                target=100*DS[y-2011] if y<=2024 else np.nan
                reported=A_CLAIMS.get(y,np.nan)
                row=dict(case=label,arm=arm,year=y,DS_cohort_pct=target,death_fraction_without_HIV=dt,exit_death_pct=pct,exit_minus_cohort_pp=pct-target,
                         ART_pct_end=100*art[j+1]/dx[j+1],ART_admin_pct=reported,ART_gap_pp=100*art[j+1]/dx[j+1]-reported,
                         ART_interrupted_end=st[j+1,:,[m.J,m.AJ]].sum(),TB_before_end=pre[j+1],TB_after_end=post[j+1],treated_end=treated[j+1],
                         HIV_reported_deaths=s.DATA['hiv_deaths'][j] if arm=='history' else np.nan,
                         **event)
                if arm=='history': rows.append(row)
                annual.append(row)
        frame=pd.DataFrame(rows)
        if steady:
            np.testing.assert_allclose(f['initial_untreated'],c.treated_annual*duration/365.25)
        rr=[]
        if rolling:
            for n in range(9,15):
                c2,f2,z2,ee,xx=s.fit_eras(c,n=n,fix=fix)
                v,w,_=s.forward(c2,z2,xx[-1],n=n,years=1)
                score=np.mean(((v[0,:2]-s.OBS[n])/s.OBS[:n].mean(axis=0))**2)
                rr.append(score)
                roll.append(dict(case=label,year=2011+n,tb_obs=s.OBS[n,0],tb=v[0,0],hiv_obs=s.OBS[n,1],hiv=v[0,1],
                                 death_obs=s.DATA['hiv_deaths'][n],death=v[0,4],norm2=score,fit=f2['fit_pct'],nll=f2['objective']))
        f.update(case=label,init_policy='steady' if steady else 'free',r0=cfg.r0,derived_share=steady_share,calendar_mortality=cfg.calendar_mortality,
                 pre_days=cfg.pre_days,weight=cfg.pre_relative,interrupt=cfg.interruption,return_years=cfg.return_years,
                 multiplier_early=cfg.rapid_rr,multiplier_late=cfg.risk,reactivation_floor_fraction=cfg.floor_fraction,
                 estimated_extra_at48=d2['extra'],rolling_pct=100*np.sqrt(np.mean(rr)) if rr else np.nan,
                 ART_2021=frame.ART_pct_end.iloc[10],ART_2025=frame.ART_pct_end.iloc[-1],
                 mean_ART_abs_pp=frame.ART_gap_pp.abs().mean(),mean_TB_death_abs_pp=frame.exit_minus_cohort_pp.abs().mean(),
                 exit_death_pct_2021=frame.exit_death_pct.iloc[10],exit_death_pct_2024=frame.exit_death_pct.iloc[13],
                 initial_before=x[0,[m.PRE,m.PREH,m.FAST]].sum(),initial_after=x[0,[m.IT,m.ITH]].sum(),
                 before_2025=frame.TB_before_end.iloc[-1],after_2025=frame.TB_after_end.iloc[-1],
                 care_deaths_history=e[:,19].sum(),care_deaths_A=a[0][:,19].sum(),care_deaths_B=b[0][:,19].sum(),
                 infection_2017_pct=-100*np.expm1(-e[6,27]),**diff)
        book.append(f)
        for name,records in [('fits',book),('annual',annual),('states',detail),('rolling',roll)]:
            if records: pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False)
        print(label,'fit/forecast/extra',*(round(f[v],4) for v in ('fit_pct','rolling_pct','extra')),flush=True)

    pd.DataFrame({'year':range(2011,2025),'cohort_n':N,'deaths':D,'fraction':DS,'ART_admin_pct':[A_CLAIMS.get(y,np.nan) for y in range(2011,2025)]}).to_csv(out/'inputs.csv',index=False)
    care=replace(init,calendar_mortality=True,interruption=.05,return_years=1.,pre_days=30.)
    test('reference',init,False,False)
    test('combined_release',s.BASE,False,False)
    for rr,name in [(.00175,'175'),(.0024,'240')]:
        orig=replace(init,r0=rr)
        cfg=replace(care,r0=rr)
        test('steady_'+name,orig,True,True)
        test('care_'+name,cfg,True,True)
        test('mortality_'+name,replace(orig,calendar_mortality=True),True,False)
        test('ART_'+name,replace(orig,interruption=.05),True,False)
        test('recognition_'+name,replace(orig,pre_days=30.),True,False)
        test('care_free_'+name,cfg,False,False)
        test('care_60d_'+name,replace(cfg,pre_days=60.),True,False)
        test('care_90d_'+name,replace(cfg,pre_days=90.),True,False)
        test('care_ART2_'+name,replace(cfg,interruption=.02),True,False)
        test('care_slow_return_'+name,replace(cfg,return_years=2.),True,False)
        test('care_fast_return_'+name,replace(cfg,return_years=.5),True,False)
        test('care_zero_early_weight_'+name,replace(cfg,pre_relative=0.),True,False)
        test('care_full_early_weight_'+name,replace(cfg,pre_relative=1.),True,False)
    test('combined_dated',replace(s.BASE,calendar_mortality=True),False,True)
    print('finished',len(book),'full fits and',len(roll),'rolling fits',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=HERE.parents[1]/'BioRelease')
    parser.add_argument('--out',type=Path,default=HERE/'Results')
    args=parser.parse_args()
    if not __debug__:raise ValueError('Do not disable assertions')
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        stage(args.root.resolve(),Path(temp))
        run(args.root.resolve(),args.out.resolve())

