"""Annual frozen disease-free indices and audit of internal and external endpoints."""
from study import *
from model import AH,NEG

def main():
    c,z=reference()
    n=len(STATE_NAMES)
    tab=pd.read_csv(OUT/'assumptions.csv')
    # General formula below applies only to the reference, changes in r0,
    # or to a re-estimated r0 profile with all other fixed assumptions unchanged.
    rows=[]
    _,mu,alpha=series(15)
    for _,line in tab[tab.test.isin(['reference','low','high'])].iterrows():
        for t in range(25):
            i=min(t,14)
            mortality=mu[i]
            md=line['mu'+str(min(t//5,2)+1)]
            d=1/c.diagnosis_years
            art=alpha[i]
            diagnosis_exit=d+c.mortality_u
            hiv=line.hiv_beta_0*np.exp(-line.hiv_pressure_decay*t)*(1+d/(art+md))/diagnosis_exit
            if n==9:
                p=1.
                react=0.
            else:
                react=line.r0*np.exp(-line.reactivation_decay*t)
                p=c.early+(1-c.early)*react/(react+mortality)
                if n==11:p/=1+c.recent_years*mortality
            tb=line.beta_T*p/(mortality+c.start*(1-c.fail_tb))
            rows.append(dict(test=line.test,year=t+2011,tb=tb,hiv=hiv,activation=react,
                    p_active=p,background=mortality,art=art,diagnosed_mortality=md))
    pd.DataFrame(rows).to_csv(OUT/'indices.csv',index=False)
    h=pd.read_csv(OUT/'history.csv')
    r=pd.read_csv(OUT/'rolling.csv')
    ans=[]
    for df,kind in [(h,'history'),(r,'forecast')]:
        for k in ('tb','hiv','death','living'):
            err=df[k]-df[k+'_obs']
            ans.append(dict(series=k,period=kind,mean_error=err.mean(),MAE=np.abs(err).mean(),
                      MAPE=100*np.abs(err/df[k+'_obs']).mean(),RMSE=np.sqrt(np.mean(err**2))))
    pd.DataFrame(ans).to_csv(OUT/'prediction_checks.csv',index=False)
    stats=[]
    for f in [0.001,0.005,0.025,0.05,0.1,0.15,0.20]:
        # Extend the likelihood function below the primary 0.005 boundary as a stress test.
        task=Problem(c,fix={'initial_untreated_tb_fraction':f})
        result,w,ev,x=task.fit(initial=np.vstack([z,seeds()]))
        stats.append(dict(**result,**comparison(*paired(c,w,x[-1]))))
    df=pd.DataFrame(stats)
    df['twice_loss_vs_constrained']=2*(df.objective-pd.read_csv(OUT/'fit.csv').objective.iloc[0])
    df.to_csv(OUT/'share_check.csv',index=False)
    print(df[['initial_untreated_tb_fraction','twice_loss_vs_constrained','extra']].round(5))
if __name__=='__main__':main()
