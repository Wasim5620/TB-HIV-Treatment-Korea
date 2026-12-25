"""Alternative calibrations including expanding-window forecasts."""
from study import *
from concurrent.futures import ProcessPoolExecutor
import argparse

tests=[
 ('reference','Revised reference',{}),
 ('constant','Constant HIV mortality',{},'constant'),
 ('crude','Crude registry rates',{},'crude'),
 ('large','73,000 active at start',dict(active_override=73000.)),
 ('all','47,252 annual starts',dict(treated_annual=47252.)),
 ('long','240-day mean course',dict(tb_days=240.)),
 ('five','Five free means',{},'adjusted',dict(initial_untreated_tb_fraction=BASE.end/(BASE.end+BASE.start))),
 ('risk3','HIV multiplier 3',dict(risk=3.)),
 ('risk6','HIV multiplier 6',dict(risk=6.)),
 ('hr28','ART risk ratio 0.28',dict(art_hr=.28)),
 ('hr44','ART risk ratio 0.44',dict(art_hr=.44)),
 ('broad','60-day non-ART median',dict(tb_median=60.)),
 ('artshort','11-day ART median',dict(delay_art=11.)),
 ('artlong','44-day ART median',dict(delay_art=44.)),
 ('noadv','No advanced progression',dict(advance=0.)),
 ('moreadv','Advanced rate 0.5/year',dict(advance=.5)),
 ('advanced','Advanced HIV ×1.5',dict(advanced_rr=1.5)),
 ('art','ART exits and residual risk',dict(interruption=.05,pressure_art=.04)),
 ('diagnosis','5.41 years to diagnosis',dict(diagnosis_years=5.41)),
 ('rapid','14-day ART linkage',dict(joint_link_days=14.)),
 ('joint','Simultaneous linkage',dict(joint_link_days=0.)),
 ('latent20','20% initially infected',dict(latent_fraction=.20)),
 ('latent40','40% initially infected',dict(latent_fraction=.40)),
 ('low','Reactivation −20%',dict(r0=.0014)),
 ('high','Reactivation +20%',dict(r0=.00210)),
 ('historyB','Historical ART delay',dict(delayed=True)),
 ('no_fail','No joint failure',dict(fail_joint=0.)),
 ('wait','22-day mean wait',dict(tb_median=22*np.log(2),delay_art=22*np.log(2))),
 ('short','Recent stage 6 months',dict(recent_years=.5)),
 ('longer','Recent stage 2 years',dict(recent_years=2.))]
def single(test,label,args,mode='adjusted',fix=None):
    arr=[]
    for n in range(9,16):
        c,f,z,e,x=fit_eras(replace(BASE,**args),n=n,mode=mode,fix=fix)
        if n==15:break
        v,w,_=forward(c,z,x[-1],n=n,years=1)
        arr.append(dict(test=test,year=Y[n],tb_obs=OBS[n,0],tb=v[0,0],hiv_obs=OBS[n,1],hiv=v[0,1],
          death_obs=DATA['hiv_deaths'][n],death=v[0,4],living_obs=DATA['hiv_living_end'][n],living=diagnosed(w)[-1],
          norm2=np.mean(((v[0,:2]-OBS[n])/OBS[:n].mean(axis=0))**2),**f))
    f.update(comparison(*paired(c,z,x[-1])))
    f.update(test=test,label=label,rolling_pct=100*np.sqrt(np.mean([r['norm2'] for r in arr])),
      joint_to_2022=e[:12,2].sum(),TB_to_2022=e[:12,0].sum(),A_H_end2025=x[-1,4].sum(),r0=c.r0,art_2021=on_art(x)[11]/diagnosed(x)[11])
    print(test,f['extra'],f['rolling_pct'],flush=True)
    return f,arr
def execute(t):
    return single(*t)
def main(workers):
    rows=[]
    rolling=[]
    with ProcessPoolExecutor(workers) as pool:
        for f,a in pool.map(execute,tests):
            rows.append(f)
            rolling.extend(a)
    pd.DataFrame(rows).to_csv(OUT/'assumptions.csv',index=False)
    df=pd.DataFrame(rolling)
    df.to_csv(OUT/'all_rolling.csv',index=False)
    df[df.test=='reference'].to_csv(OUT/'rolling.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    main(p.parse_args().workers)
