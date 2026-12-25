"""Eleven TB-HIV compartments, stratified by HIV care, for first onsets."""
from dataclasses import dataclass
import numpy as np
from numba import njit
U,D,ART,NEG,AU,AD,J,AJ=range(8)
PRE,PREH,FAST=range(11,14)  # internal phases within I_T and I_TH
S,IH,IT,ITH,AH,TTH,TH,TT,RT,LT,ET=range(11)
STATE_NAMES=('S','I_H','I_T','I_TH','A_H','T_TH','T_H','T_T','R_T','L_T','E_T')
TAGS=('undx','dx','ART','no_HIV','adv_undx','adv_dx','interrupted','adv_interrupted')
POS=(U,D,ART,AU,AD,J,AJ)
ALL=(U,D,ART,NEG,AU,AD,J,AJ)
ALLOWED=((NEG,),(U,D,J),(NEG,),POS,(AU,AD,AJ),POS,(ART,),(NEG,),ALL,ALL,ALL)
INTERNAL=ALLOWED+((NEG,),POS,(ART,))
REPORT_NAMES=('tb_onsets','hiv_diagnoses','joint_tb_onsets','deaths','diagnosed_hiv_deaths',
 'joint_treatment_starts','onsets_on_art','untreated_years_on_art','early','reactivation',
 'new_infections','latent_entries','recent_deaths','latent_deaths','hiv_incidence','hiv_deaths',
 'TB_starts','TB_exits','TB_failures','care_deaths','joint_diagnosed_deaths','joint_diagnosed_years',
 'hiv_acquired_during_tb_care','ART_years','hiv_negative_care_deaths','resolved_deaths','resolved_entries','force_tb','recognitions','interrupted','returned','infected_years','deaths_interrupted','advanced_dx')
KEYS=['beta_T','initial_untreated_tb_fraction','hiv_beta_0','hiv_pressure_decay',
      'undiagnosed_hiv_0','reactivation_decay']
class InvalidRecentStock(ValueError):pass

@dataclass(frozen=True)
class Inputs:
    population:float=50515666.
    initial_diagnosed:float=6235.
    joint:float=60.
    treated_annual:float=35627.
    active_override:float=0.
    resolved:float=1600000.
    baseline_art:float=.722
    advanced_fraction:float=0.
    latent_fraction:float=.30
    recent_years:float=1.
    recent_scale:float=1.
    early:float=.05
    r0:float=.00175
    risk:float=12.  # late activation
    rapid_rr:float=12.
    floor_fraction:float=0.
    return_years:float=1.
    pre_days:float=0.
    pre_relative:float=.5
    art_hr:float=.35
    advanced_rr:float=1.
    diagnosis_years:float=6.96
    advance:float=1/9
    mortality_u:float=1669/97438.8
    mortality_d:tuple=(1669/97438.8,)*3
    pressure_art:float=0.
    interruption:float=0.
    tb_median:float=22.
    tb_days:float=184.
    death_tb:float=.058
    death_joint:float=.15
    fail_tb:float=4/971
    fail_joint:float=.04
    joint_link_days:float=-1. # -1 national schedule, 0 simultaneous, >0 alternative mean
    delay_art:float=22.
    delayed:bool=False
    def __post_init__(self):
        if self.floor_fraction>=1 or self.return_years<=0 or self.pre_relative>1:raise ValueError('Invalid floor, off-ART spell or weighting')
        if len(self.mortality_d)!=3 or min(self.mortality_d)<=0:raise ValueError('Invalid diagnosis-era rates')
        if any(not np.all(np.isfinite(v)) or (k!='joint_link_days' and np.any(np.asarray(v)<0)) for k,v in vars(self).items()):raise ValueError('Invalid inputs')
        if min(self.tb_days,self.tb_median,self.recent_years,self.diagnosis_years,self.delay_art,self.population)<=0:raise ValueError('Zero duration or population')
        if self.joint_link_days<0 and self.joint_link_days!=-1:raise ValueError('Invalid linkage')
        if max(self.advanced_fraction,self.latent_fraction,self.baseline_art,self.early,self.art_hr,self.pressure_art,self.death_tb+self.fail_tb,self.death_joint+self.fail_joint)>1:raise ValueError('Invalid probability')
    @property
    def start(self):return 365.25*np.log(2)/self.tb_median
    @property
    def end(self):return 365.25/self.tb_days
    @property
    def treated(self):return self.treated_annual/self.end
    def params(self):
        return np.array([1/self.diagnosis_years,self.advance,self.mortality_u,self.pressure_art,self.risk,self.art_hr,
                self.advanced_rr,self.interruption,self.start,self.end,self.death_tb,self.death_joint,self.fail_tb,
                self.fail_joint,self.early,1/self.recent_years,self.delayed,365.25*np.log(2)/self.delay_art,self.joint_link_days,
                self.rapid_rr,1/self.return_years,365.25/self.pre_days if self.pre_days else 0.,self.pre_relative],float)

def initial(c,z,mu):
    beta,f,_,_,u,_=z
    if not 0<f<1:raise ValueError('Invalid untreated fraction')
    x=np.zeros((14,8))
    x[TTH,ART]=c.joint/(1+c.end*(1/c.start+c.pre_days/365.25))
    rem=np.array([u,c.initial_diagnosed*(1-c.baseline_art),c.initial_diagnosed*c.baseline_art-x[TTH,ART]])
    x[ITH,:3]=(c.joint-x[TTH,ART])*rem/rem.sum()
    rem-=x[ITH,:3]
    x[IH,:2]=rem[:2]*(1-c.advanced_fraction)
    x[AH,AU:AD+1]=rem[:2]*c.advanced_fraction
    x[TH,ART]=rem[ART]
    # Anchor total treated count by notification flow, count joint treatment once.
    x[TT,NEG]=(c.active_override-c.joint)*(1-f) if c.active_override else c.treated-x[TTH,ART]
    x[IT,NEG]=x[TT,NEG]*f/(1-f)
    x[RT,NEG]=c.resolved
    x[S,NEG]=c.population-x.sum()
    # Split untreated stock in proportion to phase lengths.
    a=c.pre_days/(c.pre_days+365.25/c.start)
    for i,j in [(IT,PRE),(ITH,PREH)]:
        x[j]=a*x[i]
        x[i]-=x[j]
    force=beta*(x[IT,NEG]+x[ITH].sum()+c.pre_relative*(x[PRE,NEG]+x[PREH].sum()))/c.population
    for row,g in ((S,NEG),(IH,U),(IH,D),(AH,AU),(AH,AD),(TH,ART)):
        inf=c.latent_fraction*x[row,g]
        x[row,g]-=inf
        loss=mu if g==NEG else (c.mortality_u if g in (U,AU) else c.mortality_d[0])
        x[ET,g]=c.recent_scale*force*x[row,g]/(1/c.recent_years+loss)
        x[LT,g]=inf-x[ET,g]
    if not np.isfinite(x).all() or x.min()<0:raise InvalidRecentStock('Infeasible starting allocation')
    return x

@njit(cache=True)
def move(a,i,g,j,k,v):
    a[i,g]-=v
    a[j,k]+=v

@njit(cache=True)
def flows(x,bt,bh,r,births,mu,art,md,pars):
    (diagnosis,advance,mu_u,eta,risk,hr,adv_rr,interrupt,start,end,dt,dj,ft,fj,
     early,omega,delayed,art_wait,link,rapid,back,recognize,weight)=pars
    a=np.zeros_like(x)
    a[S,NEG]=births
    off=on=0.
    for i in range(14):
        off+=x[i,U]+x[i,D]+x[i,AU]+x[i,AD]+x[i,J]+x[i,AJ]
        on+=x[i,ART]
    pop=x.sum()
    hf=bh*(off+eta*on)/pop
    tf=bt*(x[IT,NEG]+x[ITH].sum()+weight*(x[PRE,NEG]+x[PREH].sum()+x[FAST,ART]))/pop
    # HIV acquisition now preserves TB therapy and prior TB history.
    incident=0.
    for i,j in ((S,IH),(IT,ITH),(PRE,PREH),(TT,TTH),(RT,RT),(LT,LT),(ET,ET)):
        v=hf*x[i,NEG]
        move(a,i,NEG,j,U,v)
        incident+=v
    fast=slow=new=latent=joint=art_cases=0.
    for g in ALL:
        source=S if g==NEG else (TH if g==ART else (AH if g==AU or g==AD or g==AJ else IH))
        rr=1. if g==NEG else (risk*hr if g==ART else (risk*adv_rr if g==AU or g==AD or g==AJ else risk))
        er=1. if g==NEG else (rapid*hr if g==ART else (rapid*adv_rr if g==AU or g==AD or g==AJ else rapid))
        p=1.-(1.-early)**er
        acquire=tf*x[source,g]
        f=p*omega*x[ET,g]
        l=(1-p)*omega*x[ET,g]
        h=rr*r*x[LT,g]
        dest=IT if g==NEG else (TTH if g==ART and not delayed else ITH)
        if recognize>0:
            dest=PRE if g==NEG else (FAST if g==ART and not delayed else PREH)
        move(a,source,g,ET,g,acquire)
        move(a,ET,g,LT,g,l)
        move(a,ET,g,dest,g,f)
        move(a,LT,g,dest,g,h)
        new+=acquire
        fast+=f
        slow+=h
        latent+=l
        if g!=NEG:joint+=f+h
        if g==ART:art_cases+=f+h
    # Progression to advanced HIV is descriptive when advanced_rr=1.
    diagnoses=0.
    for i in (IH,ITH,TTH,RT,LT,ET,PREH):
        j=AH if i==IH else i
        for g,k in ((U,AU),(D,AD),(J,AJ)):
            move(a,i,g,j,k,advance*x[i,g])
    returned=stopped=adx=0.
    for i in (IH,AH,ITH,TTH,RT,LT,ET,PREH):
        adx+=diagnosis*x[i,AU]
        for g in (J,AJ):
            returned+=back*x[i,g]
            move(a,i,g,TH if i==IH or i==AH else i,ART,back*x[i,g])
        rate=365.25/link if i==TTH and link>0 else art
        for g,k in ((U,D),(AU,AD)):
            v=diagnosis*x[i,g]
            move(a,i,g,i,k,v)
            diagnoses+=v
            move(a,i,k,TH if i==IH or i==AH else i,ART,rate*x[i,k])
    for i in (TH,ITH,TTH,RT,LT,ET,PREH,FAST):
        stopped+=interrupt*x[i,ART]
        move(a,i,ART,IH if i==TH else (PREH if i==FAST else i),J,interrupt*x[i,ART])
    # Eligibility assigned at onset is lost if ART is interrupted.
    # An existing pre-recognition episode has the same scheduled exit in both arms.
    move(a,PRE,NEG,IT,NEG,recognize*x[PRE,NEG])
    for g in POS:
        move(a,PREH,g,ITH,g,recognize*x[PREH,g])
    move(a,FAST,ART,TTH,ART,recognize*x[FAST,ART])
    recognized=recognize*(x[PRE,NEG]+x[PREH].sum()+x[FAST,ART]) if recognize>0 else fast+slow
    mono=start*x[IT,NEG]
    move(a,IT,NEG,TT,NEG,mono)
    js=recognize*x[FAST,ART] if recognize>0 else (0. if delayed else art_cases)
    for g in POS:
        v=(art_wait if g==ART else start)*x[ITH,g]
        if g==U or g==AU:diagnoses+=v
        tag=ART if g==ART or link==0 else (g if g==J or g==AJ else (AD if g==AU or g==AD else D))
        move(a,ITH,g,TTH,tag,v)
        js+=v
    failures=exits=success=0.
    for g in ALL:
        i=TT if g==NEG else TTH
        j=IT if g==NEG else ITH
        failure=ft if g==NEG else fj
        dead=dt if g==NEG else dj
        out=end*x[i,g]
        move(a,i,g,j,g,out*failure)
        move(a,i,g,RT,g,out*(1.-failure-dead))
        failures+=out*failure
        exits+=out
        success+=out*(1.-failure-dead)
    death=hd=dd=jd=jp=care=ed=ld=rd=lost=0.
    for i in range(14):
        for g in ALL:
            if x[i,g]==0.:continue
            d=(dt*end if i==TT else (dj*end if i==TTH else (mu if g==NEG else (mu_u if g==U or g==AU else md))))
            val=x[i,g]*d
            a[i,g]-=val
            death+=val
            if g==J or g==AJ:lost+=val
            if g!=NEG:hd+=val
            if g==D or g==ART or g==AD or g==J or g==AJ:
                dd+=val
                if i==TTH:
                    jd+=val
                    jp+=x[i,g]
            if i==TT or i==TTH:care+=val
            if i==ET:ed+=val
            if i==LT:ld+=val
            if i==RT:rd+=val
    return a,np.array([fast+slow,diagnoses,joint,death,dd,js,art_cases,x[ITH,ART]+x[PREH,ART]+x[FAST,ART],fast,slow,
       new,latent,ed,ld,incident,hd,mono+js,exits,failures,care,jd,jp,hf*x[TT,NEG],on,
       dt*end*x[TT,NEG],rd,success,tf,recognized,stopped,returned,x[ET].sum()+x[LT].sum(),lost,adx+start*x[ITH,AU]])

@njit(cache=True)
def integrate(x,beta,hiv,react,births,mu,art,md,pars,steps):
    h=1./steps
    n=len(births)
    totals=np.zeros((n,len(REPORT_NAMES)))
    stocks=np.empty((n+1,14,8))
    stocks[0]=x
    for t in range(n*steps):
        i=t//steps
        j=t*2
        a,b,c,d=births[i],mu[i],art[i],md[i]
        k1,f1=flows(x,beta,hiv[j],react[j],a,b,c,d,pars)
        k2,f2=flows(x+.5*h*k1,beta,hiv[j+1],react[j+1],a,b,c,d,pars)
        k3,f3=flows(x+.5*h*k2,beta,hiv[j+1],react[j+1],a,b,c,d,pars)
        k4,f4=flows(x+h*k3,beta,hiv[j+2],react[j+2],a,b,c,d,pars)
        x=x+(h/6)*(k1+2*k2+2*k3+k4)
        totals[i]+=(h/6)*(f1+2*f2+2*f3+f4)
        if not np.isfinite(x).all() or x.min() < -1.e-7:return totals,stocks,False
        if (t+1)%steps==0:stocks[i+1]=x
    return totals,stocks,True

def sim(c,z,series,steps=24,x0=None,elapsed=0):
    births,mu,art=series
    years=len(births)
    x=initial(c,z,mu[0]) if x0 is None else x0
    times=elapsed+np.arange(2*years*steps+1)/(2*steps)
    md=np.asarray([c.mortality_d[min((i+elapsed)//5,2)] for i in range(years)])
    return integrate(x,float(z[0]),z[2]*np.exp(-z[3]*times),c.r0*(c.floor_fraction+(1.-c.floor_fraction)*np.exp(-z[5]*times)),
                     births,mu,art,md,c.params(),steps)

def clinical(x):
    a=x[:,:11,:].copy()
    a[:,IT]+=x[:,PRE]
    a[:,ITH]+=x[:,PREH]+x[:,FAST]
    return a

def diagnosed(x):return x[:,:,[D,AD,ART,J,AJ]].sum(axis=(1,2))
def on_art(x):return x[:,:,ART].sum(axis=1)
def validate(e,x,births):
    assert np.isfinite(e).all() and np.isfinite(x).all() and min(e.min(),x.min())>=-1e-7
    for j,valid in enumerate(INTERNAL):
        assert not np.any(x[:,j,sorted(set(ALL)-set(valid))])
    for stock,change in [(x.sum(axis=(1,2)),births-e[:,3]),(x[:,:,[J,AJ]].sum(axis=(1,2)),e[:,29]-e[:,30]-e[:,32]),(diagnosed(x),e[:,1]-e[:,4]),
          (x[:,:,list(POS)].sum(axis=(1,2)),e[:,14]-e[:,15]),
          (x[:,ET].sum(axis=1),e[:,10]-e[:,8]-e[:,11]-e[:,12]),
          (x[:,LT].sum(axis=1),e[:,11]-e[:,9]-e[:,13]),
          (x[:,[TT,TTH]].sum(axis=(1,2)),e[:,16]-e[:,17]),
          (x[:,RT].sum(axis=1),e[:,26]-e[:,25])]:
        np.testing.assert_allclose(np.diff(stock),change,atol=3.e-5,rtol=1.e-10)
    np.testing.assert_allclose(e[:,0],e[:,8]+e[:,9],atol=1.e-7)
    np.testing.assert_allclose(e[:,17],e[:,18]+e[:,19]+e[:,26],atol=1.e-7)
