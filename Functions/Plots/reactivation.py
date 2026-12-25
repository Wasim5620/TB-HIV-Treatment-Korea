"""Figure S1. Conditional likelihood profiles and projected outcomes."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
HERE = Path(__file__).resolve().parents[2]
results = HERE / "Results"
figures = HERE / "Figures"
import pandas as pd
from matplotlib import pyplot as plt

def draw():
    figures.mkdir(exist_ok=True)
    with mpl.rc_context():
        mpl.rcdefaults()
        fig,axes=plt.subplots(2,2,figsize=(7.15,5.2))
        for i,(key,title) in enumerate([('LR','Likelihood ratio'),('beta_T','Fitted TB acquisition rate per year'),('extra','Additional first episodes, 2026–2035'),('reactivation_decay','Reactivation decline per year')]):
         a=axes.flat[i]
         for k,clr,lin in [(10,'#2a62a3','--'),(11,'#00786e','-')]:
            d=pd.read_csv(results/f'Model{k}'/'reactivation.csv').sort_values('r0')
            d=d[d.r0<=.003]
            a.plot(d.r0*1e3,d[key],color=clr,ls=lin,lw=1.55,label={10: 'One latent stage', 11: 'Recent and latent'}[k])
            sel=d[d.is_best]
            a.scatter(sel.r0*1e3,sel[key],color=clr,edgecolors='white',lw=.55,zorder=4,s=27)
         if i==0:a.set_ylim(-.3,8);a.axhline(3.84146,color='#516278',lw=.9,ls=':')
         a.axvline(1.75,color='#bd542d',lw=1.1,ls=':',label='Fixed reference')
         a.grid(axis='y',color='#dce6ed',lw=.6)
         a.set_axisbelow(True);a.spines[['top','right']].set_visible(False)
         a.set_title('abcd'[i]+'   '+title,loc='left',color='#16364e',size=9.1,weight='bold')
         a.set_xlim(0,3);a.set_xticks([0,.5,1,1.5,2,2.5,3]);a.tick_params(labelsize=8.2,colors='#345')
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=3,fontsize=9)
        fig.text(.53,.085,'Initial reactivation per 1,000 person-years',ha='center',size=9)
        fig.subplots_adjust(hspace=.45,wspace=.27,left=.09,bottom=.17,right=.98,top=.94)
        for ext in ('pdf','png'):fig.savefig(figures/('FigureS1.'+ext),dpi=600)
        plt.close(fig)
