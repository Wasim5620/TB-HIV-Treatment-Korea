"""Figures S14–S15. Conditional reactivation and screening comparisons."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
HERE = Path(__file__).resolve().parents[2]
results = HERE / "Results"
figures = HERE / "Figures"
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np

@mpl.rc_context()
def draw():
    mpl.rcdefaults()
    r=results/'Inference'
    sc=results/'Screening'
    out=figures
    out.mkdir(exist_ok=True)
    ink='#142F45';muted='#455D70';rust='#B34614';teal='#00756D';blue='#225D9A';pale='#E4EFF4'
    plt.rcParams.update({'font.size':11,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':ink,'font.family':'DejaVu Sans','axes.edgecolor':'#93A7B5','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titlesize':12,'axes.titleweight':'bold','axes.titlecolor':ink})
    def prep(ax,title):
        ax.set_title(title,loc='left',pad=11)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#DDE7EC',lw=.8)
        ax.tick_params(length=3,pad=4)
    def save(fig,name):
        for fmt in ['png','pdf']:fig.savefig(out/(name+'.'+fmt),dpi=350,bbox_inches='tight',pad_inches=.085)
        plt.close(fig)
    p=pd.read_csv(r/'reactivation.csv')
    pts=p[p.is_crossing].sort_values('r0')
    x,y=pts.r0_per1000
    fig,aa=plt.subplots(1,2,figsize=(10,3.8));fig.subplots_adjust(wspace=.30,bottom=.26,left=.068,right=.98,top=.88)
    for j,a in enumerate(aa):
        prep(a,('a   National profile likelihood','b   Extra first episodes, 2026–2035')[j])
        col=['LR','extra'][j]
        a.axvspan(x,y,color=pale,zorder=-2)
        a.set_xlim(.38,2.92);a.set_ylim(0,10 if not j else 205)
        a.set_xticks([.5,1,1.5,2,2.5]);a.set_yticks([0,2,4,6,8,10] if not j else np.arange(0,201,50))
        a.set_xlabel('Initial reactivation per 1,000 person-years',fontsize=10.5)
        a.plot(p.r0_per1000,p[col],lw=2.4,color=ink)
        if j==0:
            a.axhline(3.84146,color=muted,linestyle='--',lw=1.2)
            a.text(1.12,4.19,'3.84 cutoff',fontsize=10,color=muted)
        for z,c,mark,label in [(1.75,teal,'o','1.75 per 1,000'),(2.4,rust,'D','2.40 per 1,000')]:
            v=p.loc[np.isclose(p.r0_per1000,z),col].iloc[0]
            a.plot(z,v,marker=mark,color=c,ms=8,mec='white',mew=1,label=label)
            a.annotate(f'{v:.2f}',(z,v),xytext=((6,7) if j or z>2 else (5,-3)),textcoords='offset points',color=c,fontsize=10.7,fontweight='bold')
    from matplotlib.patches import Patch
    H,L=aa[1].get_legend_handles_labels()
    fig.legend([Patch(facecolor=pale)]+H,['Nominal national profile range']+L,loc='lower center',bbox_to_anchor=(.52,-.065),ncol=3,frameon=False)
    save(fig,'FigureS14')
    obs=pd.read_csv(sc/'observed_two_year_age.csv')
    sim=pd.read_csv(sc/'simulated_two_year_risks.csv')
    fig,aa=plt.subplots(1,2,figsize=(10.1,3.95));fig.subplots_adjust(wspace=.33,bottom=.25,left=.075,right=.98,top=.86)
    a=aa[0];prep(a,'a   Negative screen in 2017')
    n=pd.read_csv(sc/'observed_2017_risks.csv').iloc[0]
    a.axhspan(n.lo_95,n.hi_95,color='#D8E1E9')
    a.axhline(n.risk_100k,color=ink,lw=1.1,ls='--')
    a.set_ylim(0,110);a.set_xlim(2016.97,2018.03);a.set_xticks([2017,2017.25,2017.5,2017.75,2018],['Jan','Apr','Jul','Oct','Dec'])
    a.set_ylabel('Cases per 100,000 people');a.set_xlabel('Assumed month of screening')
    for test,c,m,lab in [('reference',teal,'o','Reference'),('steady_mid',rust,'D','Higher reactivation')]:
     t=pd.read_csv(sc/'simulated_2017_risks.csv').query('test==@test')
     a.plot(t.entry_year,t.negative,lw=2.2,ms=5.2,color=c,marker=m,label=lab)
    a.text(2017.03,15,f'Observed   {n.risk_100k:.2f}',color=ink,fontsize=10.5)
    a=aa[1];prep(a,'b   Untreated positive screen, two years')
    a.set_xlim(-.42,2.4);a.set_ylim(0,1200);a.set_xticks([0,1,2],['Under 35','35–64','65+']);a.set_xlabel('Age at screening (years)');a.set_ylabel('Cases per 100,000 people')
    for test,c,style in [('reference',teal,':'),('steady_mid',rust,'--')]:
     v=sim.query('test==@test and entry_year==2017.5').positive.iloc[0]
     a.axhline(v,lw=2,ls=style,color=c)
    for i,row in obs.iterrows():
     v=row.risk_100k;a.errorbar(i,v,yerr=[[v-row.lo_95],[row.hi_95-v]],fmt='o',color=ink,capsize=5,mew=1.7,ms=6)
     a.text(i,row.hi_95+46,f'{v:,.0f}',color=ink,fontweight='bold',ha='center',fontsize=11)
    H,L=aa[0].get_legend_handles_labels()
    fig.legend([plt.Line2D([0],[0],color=ink,lw=2)]+H,['Observed']+L,loc='lower center',bbox_to_anchor=(.5,-.06),ncol=3,frameon=False)
    save(fig,'FigureS15')
