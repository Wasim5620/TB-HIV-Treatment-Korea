"""Figure S13. Combined biological sensitivity analysis."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
HERE = Path(__file__).resolve().parents[2]
results = HERE / "Results"
figures = HERE / "Figures"
from pathlib import Path
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

def plot_s13(results,figures):
    results,figures=Path(results),Path(figures)
    c=pd.read_csv(results/'cases.csv').set_index('test')
    i=pd.read_csv(results/'indices.csv').query('year==2035').set_index('test')
    selected=[
        ('original','Reference'),
        ('floor_10','10% reactivation floor'),
        ('early4_late12','Early 4, late 12'),
        ('stop5_return1','ART gaps, mean 1 year'),
        ('pre30_weight0.5','30 days before recognition'),
        ('pre90_weight0.5','90 days before recognition'),
        ('combined','Combined assumptions'),
        ('no_floor','No reactivation floor'),
        ('same_multiplier','Both multipliers 12'),
        ('no_gap','No ART gaps'),
        ('no_pre','No pre-recognition phase'),
        ('short_ART','11-day median wait'),
        ('long_ART','44-day median wait')]
    ids,names=zip(*selected);n=len(ids)
    yy=np.arange(n,dtype=float);yy[6:]+=.48
    dark='#14324b';teal='#00786d';blue='#26578a';slate='#465b71'
    with mpl.rc_context({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlecolor':dark,'axes.linewidth':.7,'xtick.color':slate,'ytick.color':dark,'figure.facecolor':'white'}):
        fig,axs=plt.subplots(1,3,figsize=(10.0,5.65),gridspec_kw={'width_ratios':[1.28,1,1.03]})
        fig.subplots_adjust(top=.874,bottom=.115,left=.305,right=.985,wspace=.15)
        for j,(ax,values,title,ticks,low,high,rule) in enumerate(zip(axs,[c.extra,c.rolling_pct,i.TB],
              ['a   Extra TB onsets','b   Forecast error (%)','c   TB index in 2035'],
              [[0,25,50,75,100],[5.85,5.95,6.05],[0.8,1,1.2]],[0,5.812,.77],[102,6.08,1.27],
              [c.at['original','extra'],c.at['original','rolling_pct'],1.])):
            ax.set_xlim(low,high);ax.set_ylim(yy[-1]+.64,-.64)
            ax.set_title(title,fontsize=10.2,loc='left',pad=10)
            ax.set_xticks(ticks);ax.set_axisbelow(True)
            ax.grid(axis='x',color='#dce5eb',lw=.75)
            ax.axhline(5.73,color='#93a6b4',lw=.9)
            ax.axvline(rule,color='#576c7d',lw=1.15,ls=(0,(2.4,2.4)))
            ax.set_yticks(yy,labels=names if j==0 else ['']*n)
            ax.tick_params(axis='y',length=0,pad=7,labelsize=9.7)
            ax.tick_params(axis='x',labelsize=9.5,length=3)
            if j==2:ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            for s in ['top','left','right']:ax.spines[s].set_visible(False)
            ax.spines['bottom'].set_color('#94a8b9')
            for k,y in enumerate(yy):
                col=blue if k<6 else teal
                if k in [0,6]:
                    ax.axhspan(y-.44,y+.44,color=col,alpha=.085,zorder=-2,lw=0)
                    if j==0:
                        tt=ax.get_yticklabels()[k];tt.set_weight('bold');tt.set_color(col)
                val=values[ids[k]]
                if not low<=val<=high:raise ValueError((ids[k],title,val))
                ax.plot(val,y,marker='D' if k in (0,6) else 'o',color=col,ms=6.6 if k in (0,6) else 5.6,mec='white',mew=.55)
                if j==0 or k in [0,6]:
                    ax.annotate(f'{val:.1f}' if j==0 else f'{val:.2f}',(val,y),xytext=((-6 if j==0 and k in [2,3,10] else 6),0),ha=('right' if j==0 and k in [2,3,10] else 'left'),textcoords='offset points',va='center',color=col,fontsize=9.15,fontweight='bold' if k in [0,6] else 'normal')
        figures.mkdir(exist_ok=True,parents=True)
        for ext in ['pdf','png']:fig.savefig(figures/('FigureS13.'+ext),dpi=600,bbox_inches='tight',pad_inches=.045)
        return fig

def draw():
    with mpl.rc_context():
        mpl.rcdefaults()
        fig = plot_s13(results/"Robustness", figures)
        plt.close(fig)
