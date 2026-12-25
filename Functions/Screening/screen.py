import argparse
import sys
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'inputs'
OUT = ROOT/'results'
parser = argparse.ArgumentParser(description="Screening checks for the revised Korean TB model")
parser.add_argument('--release', type=Path, help='Optional unpacked analysis for replay of national states')
parser.add_argument('--fits', type=Path, help='Optional Screening_diagnostic/fits.csv for the six fits')
parser.add_argument('--refit', action='store_true',
                    help='Use freshly fitted national trajectories and save results/annual_refit.csv')
args=parser.parse_args()
if args.refit and (args.release is None or args.fits is None):
    parser.error('--refit requires --release and --fits')
assert (args.release is None)==(args.fits is None)
OUT.mkdir(exist_ok=True)
def read(name):
    return pd.read_csv(SOURCE/(name+'.csv'))
def save(df, name):
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
def risks(df):
    df=df.copy()
    n=df.participants
    y=df.events
    df['risk_100k']=1e5*y/n
    df['lo_95']=1e5*beta.ppf(.025,y,n-y+1)
    df['hi_95']=1e5*beta.ppf(.975,y+1,n-y)
    return df

# Snapshots from released national equations. No change to rate inputs, equations or fitted values.
def national(release,fits):
    os.environ['NUMBA_DISABLE_JIT']='1'
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(release.resolve()/'Functions'))
    from run import stage
    with TemporaryDirectory(dir=ROOT) as td:
        study=stage('Robustness',Path(td)/'replica',include_saved=False)
        sys.path.insert(0,str(study))
        from study import Inputs,BASE,series,sim,validate,ET,LT,NEG,KEYS,REPORT_NAMES,paired,comparison
        combos=pd.read_csv(release/'Results/Robustness/cases.csv')
        rows=pd.concat([pd.read_csv(fits),combos.query('test=="combined"')],ignore_index=True)
        assert set(rows.test)=={'reference','steady_reference','steady_mid','steady_higher','higher','steady_upper','combined'}
        rows_out=[]
        for _,v in rows.iterrows():
            c=replace(BASE if v.test=='combined' else Inputs(),r0=v.r0,mortality_d=(v.mu1,v.mu2,v.mu3))
            z=v[KEYS].to_numpy(dtype='float64')
            births,mu,art=series(15)
            e,x,ok=sim(c,z,(births,mu,art))
            assert ok
            validate(e,x,births)
            np.testing.assert_allclose(comparison(*paired(c,z,x[-1]))['extra'],v.extra,rtol=0,atol=.0001)
            for j in range(6,11):
                rows_out.append(dict(test=v.test,year=2011+j,acquisition_force=e[j,REPORT_NAMES.index('force_tb')],
                    mortality=mu[j],recent_start=x[j,ET,NEG],recent_end=x[j+1,ET,NEG],
                    latent_start=x[j,LT,NEG],latent_end=x[j+1,LT,NEG],initial_reactivation=c.r0,
                    decline=v.reactivation_decay,floor_fraction=c.floor_fraction,recent_years=c.recent_years,
                    early_probability=c.early,extra_first_onsets=v.extra))
        return pd.DataFrame(rows_out)
if args.release:
    annual=national(args.release,args.fits)
    if (SOURCE/'annual.csv').exists():
        old=read('annual')
        assert old[['test','year']].equals(annual[['test','year']])
        if args.refit:
            # The national states, fitted decline and treatment contrast can change after refitting.
            fixed=['mortality','initial_reactivation','floor_fraction','recent_years','early_probability']
            np.testing.assert_allclose(old[fixed].to_numpy(float),annual[fixed].to_numpy(float),
                                       rtol=1e-8,atol=1e-7)
        else:
            np.testing.assert_allclose(old.iloc[:,1:].to_numpy(float),annual.iloc[:,1:].to_numpy(float),
                                       rtol=1e-8,atol=1e-7)
    elif not args.refit:
        annual.to_csv(SOURCE/'annual.csv',index=False)
    if args.refit:
        annual.to_csv(OUT/'annual_refit.csv',index=False)
if not args.refit:
    annual=read('annual')

# Empirical summaries. Table 1 is a person-time comparison, unlike the other two tables.
pooled=read('phwr_2017_2020_rates')
pooled['observed_rate']=1e5*pooled.events/pooled.person_years
pooled['mean_years']=pooled.person_years/pooled.participants
save(pooled,'observed_rates')
ages=read('phwr_2017_age')
igra=read('phwr_2017_igra')
assert tuple(ages[['participants','events']].sum())==(810294,570)
assert tuple(igra.iloc[:-1,1:].sum())==(810294,570)
obs2017=risks(pd.DataFrame([
    ('negative',*igra.iloc[0,1:]),
    ('untreated_positive',*igra.iloc[1:6,1:].sum()),
    ('positive_no_military',*(igra.iloc[1:6,1:].sum()-igra.iloc[6,1:])),
    ('all',*ages[['participants','events']].sum())],columns=['group','participants','events']))
save(obs2017,'observed_2017_risks')
ages['share_pct']=100*ages.participants/ages.participants.sum()
save(risks(ages),'observed_2017_ages')
t=read('phwr_2017_2018_untreated')
assert tuple(t[['participants','events']].sum())==(97688,384)
strata=t.groupby('interferon').participants.sum()
mixture=strata/strata.sum()
t['weight']=t.interferon.map(mixture)
t['weighted_risk']=1e5*t.weight*t.events/t.participants
save(risks(t),'observed_two_year_age_interferon')
age_rates=risks(t.groupby('age',sort=False)[['participants','events']].sum().reset_index())
age_rates['standardized_risk_100k']=age_rates.age.map(t.groupby('age').weighted_risk.sum())
save(age_rates,'observed_two_year_age')
print('Observed two-year risks per 100,000')
print(age_rates.round(2).to_string(index=False))
print('2017 enrollment follow-up through April 2021')
print(obs2017.round(2).to_string(index=False))

# Time since 1 Jan 2011, in years. Apply the same monthly propagation used
# in the archived check. No refitting, treatment or feedback from simulated groups.
D=30/365.25
end_apr=10+120/365
class Cohort:
    def __init__(self,f):
        self.years={int(x.year-2011):x for x in f.itertuples()}
    def start_mix(self,s):
        i=int(s)
        v=self.years[i]
        e=v.recent_start+(s-i)*(v.recent_end-v.recent_start)
        l=v.latent_start+(s-i)*(v.latent_end-v.latent_start)
        return e/(e+l)
    def trace(self,s,end,clock='screen',frequency=12):
        # Columns begin susceptible, recently infected, and remotely infected.
        u=np.vstack([np.eye(3),np.zeros((2,3))])
        mix=self.start_mix(s)
        weighted=np.array([[1.,0.],[0.,mix],[0.,1-mix]])
        y=s
        for k,stop in enumerate((s+D,end)):
            while y<stop-1.e-10:
                i=int(y+1.e-9)
                dt=min(1/frequency,stop-y,i+1-y)
                v=self.years[i]
                b=v.acquisition_force
                m=v.mortality
                w=1/v.recent_years
                p=v.early_probability
                a=v.floor_fraction
                r=v.initial_reactivation*(a+(1-a)*np.exp(-v.decline*(y+dt*.5)))
                Q=np.array([[-b-m,0.,0.,0.,0.],[b,-w-m,0.,0.,0.],[0.,w*(1-p),-m-r,0.,0.],
                            [0.,w*p,r,0.,0.],[1.,1.,1.,0.,0.]])
                u=expm(Q*dt)@u
                y+=dt
            if k==0:
                early_cases=u[3].copy()
                u[3]=0.
                if clock=='post30':u[4]=0.
        # Condition on no diagnosis within 30 days. The numerator excludes
        # those cases. The cumulative denominator includes deaths among enrollees.
        risk=1.e5*(u[3]@weighted)/(1-early_cases@weighted)
        rate=1.e5*(u[3]@weighted)/(u[4]@weighted)
        assert np.min(u)>=-1.e-12
        return risk,rate,mix,u[3]*1.e5/(1-early_cases),1-early_cases
rates=[]
mix_out=[]
cum=[]
twoyear=[]
for name,frame in annual.groupby('test',sort=False):
    sim=Cohort(frame)
    extra=frame.extra_first_onsets.iloc[0]
    for label,s,clock in [('archived_Jan',6.,'post30'),('clock_from_test_Jan',6.,'screen'),('clock_from_test_Jul',6.5,'screen')]:
        vals=[sim.trace(s,s+duration+(D if clock=='post30' else 0.),clock=clock)[1][i] for i,duration in enumerate(pooled.mean_years)]
        rates.append(dict(test=name,scenario=label,negative=vals[0],positive=vals[1],ratio=vals[1]/vals[0]))
    for start in [6.,6.+.25,6.5,6.75,6.+364/365]:
        pred,_,mix,_,_=sim.trace(start,end_apr)
        pred_check=sim.trace(start,end_apr,frequency=48)[0]
        assert np.max(abs(pred_check-pred))<.02
        em=(pred[0]*724480+pred[1]*85814)/810294
        cum.append(dict(test=name,entry_year=2011+start,years=end_apr-start,negative=pred[0],positive=pred[1],
            recent_positive_fraction=mix,all=em,ratio=pred[1]/pred[0],
            pred_to_obs_negative=pred[0]/obs2017.risk_100k[0],pred_to_obs_positive=pred[1]/obs2017.risk_100k[1],
            pred_to_obs_positive_no_military=pred[1]/obs2017.risk_100k[2],extra_first_onsets=extra))
    for start in (6.,6.5,7.,7.5,7.+364/365):
        pred,_,mix,component,eligible=sim.trace(start,start+2.)
        assert np.max(abs(sim.trace(start,start+2.,frequency=48)[0]-pred))<.02
        for rec in age_rates.itertuples():
            target=rec.risk_100k
            # Invert the mixture of the two cumulative risks for recent and latent
            # infection among people still eligible after the 30-day exclusion.
            f=(target-component[2])/(component[1]-component[2])
            possible=0<=f<=1
            # Convert an eligible fraction back to a fraction at the test date.
            q= f*eligible[2]/((1-f)*eligible[1]+f*eligible[2]) if possible else np.nan
            if possible:
                a,b=q*eligible[1],(1-q)*eligible[2]
                assert abs((a*component[1]+b*component[2])/(a+b)-target)<1e-7
            mix_out.append(dict(test=name,entry_year=start+2011,age=rec.age,
                        observed_two_year_risk=target,simulated_two_year_risk=pred[1],
                        pure_recent=component[1],pure_remote=component[2],
                        screened_recent_pct_if_national_mix=100*mix,
                        required_recent_pct_if_only_mix_changes=100*q,
                        feasible_for_point_estimate=possible))
        twoyear.append(dict(test=name,entry_year=start+2011,positive=pred[1],recent_positive_fraction=mix,
                pure_recent=component[1],pure_remote=component[2],extra_first_onsets=extra))
rates=pd.DataFrame(rates)
cum=pd.DataFrame(cum)
twoyear=pd.DataFrame(twoyear)
np.testing.assert_allclose(rates.query('test=="reference" and scenario=="archived_Jan"')[['negative','positive']].to_numpy()[0],[21.66056,101.65677],atol=.0001)
np.testing.assert_allclose(rates.query('test=="combined" and scenario=="archived_Jan"')[['negative','positive']].to_numpy()[0],[23.96904,94.43398],atol=.0001)
if args.fits:
    base=pd.read_csv(args.fits).set_index('test')
    for scenario,col in [('archived_Jan','published'),('clock_from_test_Jan','time_included')]:
        got=rates[rates.scenario==scenario].set_index('test').loc[base.index,['negative','positive']]
        np.testing.assert_allclose(got.values,base[[col+'_neg',col+'_pos']].values,rtol=1e-6,atol=.00001)
save(rates,'followup_clock_rates')
mix_out=pd.DataFrame(mix_out)
save(mix_out,'two_year_mix_test')
print(mix_out[(mix_out.entry_year==2017.5)&mix_out.test.isin(['steady_mid','reference'])].round(4).to_string(index=False))
save(cum,'simulated_2017_risks')
save(twoyear,'simulated_two_year_risks')
print('July 2017 through April 2021, cumulative per 100,000')
print(cum[cum.entry_year==2017.5].round(3).to_string(index=False))
print('Simulated two-year cumulative risks per 100,000')
print(twoyear.groupby('test').positive.agg(['min','max']).round(2))
print('Timing test')
print(rates[rates.test.isin(['reference','combined','steady_mid'])].round(2).to_string(index=False))

# This figure keeps the two time horizons separate and marks date sensitivity.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'text.color':'#163249',
                     'axes.labelcolor':'#163249','axes.titlecolor':'#163249',
                     'xtick.color':'#365267','ytick.color':'#163249','pdf.fonttype':42})
fig=plt.figure(figsize=(12.5,5.55))
ax=fig.add_axes([.18,.30,.30,.46])
bx=fig.add_axes([.65,.30,.32,.46])
navy='#163249';teal='#007E73';orange='#B74A26'
for p,lim,ticks in [(ax,560,[0,100,200,300,400,500]),(bx,1200,[0,300,600,900,1200])]:
    p.set_axisbelow(True);p.grid(axis='x',color='#DEE7EA');p.spines[['left','right','top']].set_visible(False)
    p.spines['bottom'].set_color('#99ACB5')
    p.set_xlim(0,lim);p.set_xticks(ticks);p.tick_params(axis='y',length=0,pad=9)
    p.xaxis.set_major_formatter(FuncFormatter(lambda n,_:f'{n:,.0f}'))
    p.set_xlabel('Cumulative TB events per 100,000 people',labelpad=9)
def show(p,y,v,low,high,col,mark):
    p.plot([low,high],[y,y],lw=2.3,color=col,solid_capstyle='round')
    p.plot(v,y,marker=mark,markersize=7,color=col,linestyle='')
ax.set_ylim(-.64,1.65)
ax.set_yticks([1,0],['Negative IGRA','Untreated positive IGRA'])
for i,key in enumerate(['negative','positive']):
    obs=obs2017.iloc[i]
    show(ax,1.25-i,obs.risk_100k,obs.lo_95,obs.hi_95,navy,'o')
    for j,(name,col,mark) in enumerate([('reference',teal,'s'),('steady_mid',orange,'D')]):
        run=cum[cum.test==name]
        show(ax,1.-i-.25*j,run.loc[run.entry_year.eq(2017.5),key].iloc[0],run[key].min(),run[key].max(),col,mark)
bx.set_ylim(-.5,2.52)
bx.set_yticks([2,1,0],['Under 35','35–64','65 or older'])
for i,row in age_rates.iterrows():
    show(bx,2-i,row.risk_100k,row.lo_95,row.hi_95,navy,'o')
    bx.text(row.hi_95+33,2-i,f'{row.risk_100k:,.0f}',va='center',ha='left',weight='bold')
fig.text(.022,.926,'A   Screening results in 2017',fontsize=15,weight='bold')
fig.text(.022,.859,'Follow-up through 30 April 2021',fontsize=11)
fig.text(.519,.926,'B   Two-year risk by age',fontsize=15,weight='bold')
fig.text(.519,.859,'Untreated positive IGRA in 2017–2018',fontsize=11)
handles=[Line2D([],[],color=c,marker=m,lw=2,label=t) for c,m,t in [
    (navy,'o','Observed, exact 95% interval'),(teal,'s','Reference, entry dates varied'),
    (orange,'D','Higher reactivation, entry dates varied')]]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.083),ncol=3,frameon=False)
fig.text(.5,.037,'Model points use mid-2017 entry. Bars span the five start dates tested. The model provides no age-specific estimates.',ha='center',fontsize=10,color='#365267')
for ext in ['png','pdf']:
    fig.savefig(OUT/('screening_comparison.'+ext),dpi=200)
plt.close(fig)
