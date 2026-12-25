"""Check all archived treatment-timing fits using temporary copies. Python 3.14.
Example: python audit_states.py --root "path/to/models" --out "path/to/report"
The study folders are never written to. Inputs must be the four revised folders.
"""
from pathlib import Path
from dataclasses import replace
from tempfile import TemporaryDirectory
import argparse,sys,os,subprocess,shutil
for key in ('OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
folders={'R9':'Model9 revised','R10':'Model10 revised','R11':'Model11 revised','C11':'Model11 robustness'}
args=argparse.ArgumentParser(description=__doc__)
args.add_argument('--root',type=Path,default=next((p for p in here.parents if (p/'Model11 revised').is_dir() or (p/'Functions/Model9').is_dir()),here.parent))
args.add_argument('--out',type=Path)
args.add_argument('--key',choices=folders,help=argparse.SUPPRESS)
a=args.parse_args()
root=a.root.resolve()
split=(root/'Functions/Model9').is_dir()
alt={'R9':'Model9','R10':'Model10','R11':'Model11','C11':'Robustness'}
def path(k,part):
    if split:return root/part/alt[k]
    return root/folders[k]/('' if part=='Functions' else part)
out=(a.out or (root/'Results/State_checks' if split else here/'Results')).resolve()
for k in folders:
    assert (path(k,'Results')/'inputs.json').is_file(),path(k,'Results')
    for part in ['Functions','Data','Results']:
        assert path(k,part) not in out.parents and path(k,part)!=out
out.mkdir(parents=True,exist_ok=True)
if a.key is None:
    with TemporaryDirectory() as temp:
        tmp=Path(temp)
        for key in ['R11','C11','R10','R9']:
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--root',str(root),'--out',str(tmp/key),'--key',key],check=True)
        for f in sorted((tmp/'R11').glob('*.csv')):
            frames=[pd.read_csv(tmp/key/f.name,keep_default_na=False) for key in folders]
            pd.concat(frames,ignore_index=True).to_csv(out/f.name,index=False)
    print('Verified',', '.join(folders))
    sys.exit()
key=a.key
src=path(key,'Functions')
combined=key=='C11'
def rd(k):return pd.read_csv(path(key,'Results')/(k+'.csv'))
def save(frame,k):
    t=pd.DataFrame(frame).copy()
    t.insert(0,'fit',key)
    t.to_csv(out/(k+'.csv'),index=False)
def near(u,v,atol=.00005):
    np.testing.assert_allclose(np.asarray(u,float),np.asarray(v,float),rtol=1e-10,atol=atol)
def nrmse(e):return 100*np.mean(((e[:,:2]-study.OBS)/study.OBS.mean(axis=0))**2)**.5
tmp=TemporaryDirectory()
td=Path(tmp.name)
os.environ['NUMBA_CACHE_DIR']=str(td/'cache')
for f in src.glob('*.py'):shutil.copy2(f,td/f.name)
shutil.copytree(path(key,'Data'),td/'Data')
(td/'Results').mkdir()
for n in ['inputs.json','fit.csv']:
    shutil.copy2(path(key,'Results')/n,td/'Results'/n)
sys.path.insert(0,str(td))
import study,model as m
c,z=study.reference()
s=study.series(15)
# Conditions A and B use a common initial population and historical trajectory.
def run(c,z):
    h,x,ok=m.sim(c,z,s)
    assert ok
    m.validate(h,x,s[0])
    a1,b1=study.paired(c,z,x[-1])
    return h,x,a1,b1,study.comparison(a1,b1)
h,x,aa,bb,v=run(c,z)
center=rd('fit').iloc[0]
near(center.extra,v['extra'])
near(center.fit_pct,nrmse(h))
deaths=[]
for p in [.058,.099,.153]:
    for start in ([2011] if p==.058 else [2011,2026]):
        test=replace(c,death_tb=p)
        if start==2011:eh,xh,A,B,effect=run(test,z)
        else:
            eh,xh=h,x
            A,B=study.paired(test,z,x[-1])
            effect=study.comparison(A,B)
        deaths.append(dict(begin=start,death_tb=p,death_joint=test.death_joint,
            fit_pct=nrmse(eh),history_care_deaths=eh[:,19].sum(),history_care_exits=eh[:,17].sum(),
            history_deaths_HIV=eh[-5:,4].sum(),resolved_end_2025=xh[-1,m.RT].sum(),
            care_deaths_A=A[0][:,19].sum(),care_deaths_B=B[0][:,19].sum(),
            resolved_end_2035_A=A[1][-1,m.RT].sum(),resolved_end_2035_B=B[1][-1,m.RT].sum(),
            A_onsets=effect['cum_A'],B_onsets=effect['cum_B'],extra_onsets=effect['extra'],
            change_onsets=effect['extra']-v['extra']))
save(deaths,'tb_exit_assumptions')
print(key,'course mortality',[(r['begin'],r['death_tb'],round(r['extra_onsets'],5),round(r['history_care_deaths']),round(r['resolved_end_2025'])) for r in deaths],flush=True)

# All permitted states including the internal recognition phases.
names=list(m.STATE_NAMES)
stages=names+(['pre_T','pre_TH','pre_fast'] if combined else [])
allow=m.INTERNAL if combined else m.ALLOWED
n=len(names)
clinical=m.clinical if combined else lambda xx:xx
positions=[(j,g) for j,opt in enumerate(allow) for g in opt]
assert len(positions)=={'R9':24,'R10':30,'R11':36,'C11':57}[key]
assert len([g for opt in m.ALLOWED for g in opt])=={'R9':24,'R10':30,'R11':36,'C11':48}[key]
def pack(xx):
    assert np.isfinite(xx).all() and xx.min()>=0
    for j,opt in enumerate(allow):assert not xx[:,j,sorted(set(m.ALL)-set(opt))].any()
    y=clinical(xx)
    near(xx.sum(axis=(1,2)),y.sum(axis=(1,2)))
    return y.sum(axis=2),np.stack([xx[:,i,g] for i,g in positions],axis=1)
def stack(x,a,b):return np.concatenate([x,a[1],b[1]])
X=stack(x,aa,bb);stock,cells=pack(X)
T=rd('stocks')
near(T[names].values,stock);near(T.N,stock.sum(axis=1))
assert list(T.arm)==['history']*16+['A']*11+['B']*11
assert list(T.january)==list(range(2011,2027))+2*list(range(2026,2037))
strata=rd('strata').set_index(['arm','january','state','group'])['count']
assert strata.index.is_unique and len(strata)==len(T)*sum(map(len,m.ALLOWED))
y=clinical(X)
for i,opt in enumerate(m.ALLOWED):
    for g in opt:
        near(y[:,i,g],[strata[(k,j,names[i],m.TAGS[g])] for k,j in zip(T.arm,T.january)])
if combined:
    raw=rd('internal')
    for i,g in positions:near(raw[stages[i]+'_'+m.TAGS[g]],X[:,i,g])
ev=rd('events');near(np.concatenate([h,aa[0],bb[0]]),ev[list(m.REPORT_NAMES)])
# All 300 stored bootstrap parameter vectors per fit, without re-estimation.
bt=rd('bootstrap')
assert len(bt)==300 and bt.converged.all()
draw=[];dd=[]
for _,rec in bt.iterrows():
    eh,xh,A,B,ef=run(c,rec[m.KEYS].to_numpy(float))
    near(ef['extra'],rec.extra)
    xx=stack(xh,A,B)
    ss,cc=pack(xx)
    draw.append(ss)
    dd.append(cc)
def bounds(y):return np.quantile(np.stack(y),[.025,.975],axis=0)
def intervals(z,sets,labels):
    lo,hi=bounds(sets)
    rows=[]
    for r,t in enumerate(T.itertuples()):
        for j,(name,tag) in enumerate(labels):
            rows.append(dict(arm=t.arm,january=t.january,state=name,group=tag,people=z[r,j],
                             boot_025=lo[r,j],boot_975=hi[r,j]))
    return rows
save(intervals(stock,draw,[(s,'all') for s in names]),'clinical_counts')
save(intervals(cells,dd,[(stages[i],m.TAGS[g]) for i,g in positions]),'internal_counts')
print(key,'checked',len(positions),'allowed cells and 300 bootstrap runs',flush=True)
# Independent flow tests of off-diagonal nonnegative rates and clinical interpretation.
tests=[]
def probe(r,g,delayed=False):
    xx=np.zeros_like(x[0]);xx[r,g]=1.
    return m.flows(xx,z[0],z[2],getattr(c,'r0',0.),0.,s[1][0],s[2][0],c.mortality_d[0],replace(c,delayed=delayed).params())
for i,g in positions:
    for arm in (False,True):
        dx,hz=probe(i,g,arm)
        assert abs(dx.sum()+hz[3])<1.e-9 and min(hz)>=0
        dx[i,g]=0
        assert dx.min()>=0
        for j,opt in enumerate(allow):
            assert not dx[j,sorted(set(m.ALL)-set(opt))].any()
        if i==m.ITH and g in (m.U,m.AU):
            near(hz[1],1/c.diagnosis_years+c.start)
        if i in (m.TT,m.TTH):near(hz[17],c.end)
        if i==m.RT:near(hz[0],0.)
        tests.append(dict(state=stages[i],group=m.TAGS[g],arm='B' if arm else 'A',
                    deaths=hz[3],HIV_diagnoses=hz[1],TB_onsets=hz[0],TB_starts=hz[16],
                    destinations=int((dx>0).sum())))
save(tests,'transition_checks')
# At the same mixed population, only ART onset routing may differ.
for j in [0,14,15]:
    def flow(delayed):return m.flows(x[j],z[0],z[2],getattr(c,'r0',0.),0.,s[1][0],s[2][0],c.mortality_d[0],replace(c,delayed=delayed).params())
    da,ha=flow(False);db,hb=flow(True);change=np.zeros_like(da)
    change[m.FAST if combined else m.TTH,m.ART]=ha[6]
    change[m.PREH if combined else m.ITH,m.ART]=-ha[6]
    near(da-db,change)
    near(ha[:5],hb[:5])
    assert ha[6]>0
# Recreate primary parameter diagnostics, separate modeled latent states and reported counts.
P=rd('profile_ranges')
assert set(P.parameter)==set(m.KEYS+['phi_tb','phi_hiv'])
params=[]
for p in P.itertuples():
    u=p.parameter
    near(center[u],p.estimate)
    val=bt[u].to_numpy()
    low,med,high=np.quantile(val,[.025,.5,.975])
    assert np.isfinite(val).all() and val.min()>=0
    assert p.lower-1e-6<=p.estimate<=p.upper+1e-6
    params.append(dict(parameter=u,estimate=p.estimate,profile_lower=p.lower,profile_upper=p.upper,
        boundary_left=p.lower_bound,boundary_right=p.upper_bound,
        boot025=low,boot50=med,boot975=high,
        lower_hits=int((val<=p.search_lower+1.e-7).sum()),upper_hits=int((val>=p.search_upper-1.e-3).sum())))
save(params,'parameters')
# Re-run the six out-of-window projections at saved training fits. Confirm training-only mortality numerators and exposures.
def packmort(t,eh):
    res=[]
    for j in range(0,t,5):
        w=slice(j,min(j+5,t))
        total_deaths=study.DATA['hiv_deaths'][w].sum()
        exposed=study.PY[w].sum()
        res.append((total_deaths-eh[w,20].sum())/(exposed-eh[w,21].sum()))
    return res+[res[-1]]*(3-len(res))
near(packmort(15,h),c.mortality_d,2e-7)
roll=rd('rolling')
if combined:roll=roll[roll.test=='combined']
assert list(roll.year)==list(range(2020,2026))
for rec in roll.itertuples():
    t=rec.year-2011
    c1=replace(c,mortality_d=(rec.mu1,rec.mu2,rec.mu3))
    z1=np.array([getattr(rec,k) for k in m.KEYS])
    hx,xx,ok=m.sim(c1,z1,study.series(t));assert ok
    near(packmort(t,hx),c1.mortality_d,2e-7)
    hp,xp,_=study.forward(c1,z1,xx[-1],n=t,years=1)
    near([rec.tb,rec.hiv,rec.death,rec.living],[hp[0,0],hp[0,1],hp[0,4],m.diagnosed(xp)[-1]])
R=roll.set_index('year')
pop=pd.read_csv(path(key,'Data')/'resident_population.csv').set_index('year').iloc[:,0]
rows=[]
for j,yr in enumerate(range(2011,2026)):
    rec=R.loc[yr] if yr in R.index else None
    rows.append(dict(year=yr,N_end=stock[j+1].sum(),registered_end=pop[yr],gap_pct=100*(stock[j+1].sum()/pop[yr]-1),
      TB_obs=study.OBS[j,0],TB_fitted=h[j,0],TB_rolling=rec.tb if rec is not None else np.nan,
      HIV_obs=study.OBS[j,1],HIV_fitted=h[j,1],HIV_rolling=rec.hiv if rec is not None else np.nan,
      diagnosed_deaths_obs=study.DATA['hiv_deaths'][j],diagnosed_deaths_model=h[j,4],
      diagnosed_deaths_rolling=rec.death if rec is not None else np.nan,
      living_diagnosed_obs=study.DATA['hiv_living_end'][j],living_diagnosed_model=m.diagnosed(x)[j+1],
      living_diagnosed_rolling=rec.living if rec is not None else np.nan))
save(rows,'yearly_checks')
rows=[]
advanced=[m.AU,m.AD]+([m.AJ] if combined else [])
D=m.diagnosed(X);A=m.on_art(X);U=X[:,:,[m.U,m.AU]].sum(axis=(1,2))
adv=X[:,:,advanced].sum(axis=(1,2))
for i,r in enumerate(T.itertuples()):
    rows.append(dict(arm=r.arm,january=r.january,living_HIV=D[i]+U[i],undiagnosed=U[i],diagnosed=D[i],
         ART=A[i],ART_pct_of_diagnosed=100*A[i]/D[i],ART_outside_TH=A[i]-r.T_H,
         advanced_off_ART=adv[i],advanced_outside_AH=adv[i]-r.A_H,
         untreated_TB=r.I_T+r.I_TH,treated_TB=r.T_T+r.T_TH,
         active_TB_with_HIV=r.I_TH+r.T_TH,infected_no_disease=getattr(r,'E_T',0)+getattr(r,'L_T',0) if n>9 else np.nan))
save(rows,'care_totals')
# Calculate status sensitivity at unchanged parameters, including the latent/active subgroups.
past=[]
for speed in [0.,c.advance,.5]:
    altc=replace(c,advance=speed)
    he,xh,A1,B1,ef=run(altc,z)
    past.append(dict(advance=speed,max_change_in_fitted_counts=abs(he[:,:2]-h[:,:2]).max(),
                     A_H_end2025=xh[-1,m.AH].sum(),advanced_end2025=xh[-1][:,advanced].sum(),
                     extra_onsets=ef['extra']))
save(past,'advanced_stage')
def pct(x):return float(100*x)
E=[]
def test(name,period,predicted,observed,unit,relation,source,comment):
    E.append(dict(quantity=name,period=period,model=predicted,comparator=observed,unit=unit,
                  comparison_type=relation,source=source,qualification=comment))
for begin in (2020,2021):
    ids=R.index>=begin
    test('Deaths among people with diagnosed HIV',str(begin)+'-25',R.death[ids].sum(),R.death_obs[ids].sum(),'people',
         'one-year forecasts','HIV','Sum of annual one-step projections. The training windows overlap.')
for j in (0,5,10):
    test('Deaths among people with diagnosed HIV',str(2011+j)+'-'+str(2015+j),h[j:j+5,4].sum(),
         study.DATA['hiv_deaths'][j:j+5].sum(),'people','calibration','HIV','Deaths and diagnosed person-time inform the era-specific hazard.')
test('Living diagnosed HIV','end 2025',D[15],study.DATA['hiv_living_end'][-1],'people','calibration overlap','HIV','Also enters person-time for mortality inputs.')
test('Living diagnosed HIV','end 2025',R.loc[2025].living,R.loc[2025].living_obs,'people','one-year forecast','HIV','Trained to end 2024.')
test('ART among diagnosed','2021',pct(A[11]/D[11]),95.5,'percent','different definitions','ART','Point occupancy versus at least one prescription in an administrative window.')
test('TB cases with HIV','2011-22',h[:12,2].sum(),931,'events or people','context only','COHORT','First onsets versus registrations. Initial overlap informed by same source.')
test('TB treatment starts with HIV','2011-22',h[:12,5].sum(),931,'events or people','context only','COHORT','Repeat treatment courses allowed. Denominators differ.')
test('Share of TB with HIV','2011-22',pct(h[:12,2].sum()/h[:12,0].sum()),pct(931/373812),'percent','context only','COHORT','New onsets versus all linked registrations.')
test('Death during TB care','2021',pct(h[10,19]/h[10,17]),15.3,'percent','different definitions','MORT','All model exits versus drug-susceptible treatment cohorts. Non-HIV exit share fixed at 5.8%.')
test('Treated TB','start 2011',T.T_T[0]+T.T_TH[0],35627*184/365.25,'people','assumed input','FLOW','Annual notifications times assumed mean treatment duration.')
test('Untreated TB','start 2011',T.I_T[0]+T.I_TH[0],35627*(1/c.start+getattr(c,'pre_days',0)/365.25),'people','scale check','FLOW','Proxy assumes steady entry and a common wait. Pre-recognition period included where relevant.')
if n>9:
    inf=stock[5:7,m.LT:].sum()/stock[5:7].sum()
    test('Recent plus latent TB','2016',pct(inf),33.2,'percent','different definitions','TST','Mean of adjacent stocks divided by mean population versus positive skin tests. Starting infection fraction is assumed.')
if combined:
    test('Advanced at diagnosis','2025',pct(h[14,33]/h[14,1]),pct(201/530),'percent','different definitions','HIV','Descriptive stage flag versus recorded CD4 under 200 among tested diagnoses. 530 of 659 had results.')
save(E,'evidence')
tmp.cleanup()
