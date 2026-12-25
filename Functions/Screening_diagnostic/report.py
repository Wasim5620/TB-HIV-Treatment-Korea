from pathlib import Path
import pandas as pd, numpy as np, zipfile
d=Path(__file__).resolve().parent
f=pd.read_csv(d/'fits.csv').set_index('test')
t=pd.read_csv(d/'rolling.csv')
q=pd.read_csv(d/'observed.csv').set_index('group')
assert len(f)==6 and len(t)==36 and f.converged.all() and all(t.groupby('test').size()==6)
assert np.allclose(f.rolling_pct,100*np.sqrt(t.groupby('test').norm2.mean().loc[f.index]))
assert np.allclose(f.extra,f.early+f.late)
assert np.allclose(f.initial_active,f.initial_treated+f.initial_untreated)
n=q.loc['negative'];p=q.loc['positive']
delta=100*(1-f.loc['steady_mid','extra']/f.loc['reference','extra'])
r=f.loc['steady_mid']
notes=f"""# Can the national fit and the Korean screening results agree more closely?

**They can agree more closely, but the estimate of the treatment effect changes substantially.** With initial reactivation set to 0.00240 per year and the starting untreated share fixed by a steady-flow approximation, the model projected {r.extra:.2f} additional first TB episodes nationally in 2026–2035 under delayed treatment. That is {delta:.1f}% below the reference value of 64.66. The model still understates the historical prevalence estimate.

This is an exploratory diagnostic. We selected settings after reviewing the screening results. These runs do not establish an optimal reactivation rate or constitute independent validation. The manuscript and public repository have been left unchanged.

## Six fresh fits and 36 rolling forecasts

The model equations, national observations, age aggregation and treatment definitions are identical to the Model 11 reference. We refitted each specification over 2011–2025 and again at six annual forecast origins. Mortality rates were updated within training periods. Under the estimated rule the initial untreated fraction without HIV is fitted. Under the steady rule it equals the assumed mean untreated waiting time divided by the sum of this wait and the mean treatment duration. This fixes the share at about 14.7%. The waiting time of 31.74 days assumes an exponential distribution with median 22 days. Treatment lasts 184 days on average in the model.

| Initial reactivation per year | Starting rule | Untreated TB | Total active TB | Fit error | Forecast error | After negative screen | Untreated positive screen | Rate ratio | Extra first episodes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for _,v in f.sort_values(['r0','untreated']).iterrows():
 notes+=f"| {v.r0:.5f} | {v.untreated} | {v.initial_untreated:,.0f} | {v.initial_active:,.0f} | {v.fit_pct:.2f}% | {v.rolling_pct:.2f}% | {v.published_neg:.2f} | {v.published_pos:.2f} | {v.published_ratio:.2f} | {v.extra:.2f} |\n"
notes+=f"""
## What we can compare

The [Korean screening report, Table 1](https://doi.org/10.56786/PHWR.2024.17.31.2) gives 314 notifications in 3,208,034.8 person-years after a negative IGRA and 399 in 328,648.7 person-years after an untreated positive IGRA. Rates per 100,000 person-years were {n.observed_rate:.2f} and {p.observed_rate:.2f}. The observed rate ratio was {p.observed_rate/n.observed_rate:.2f}. Under simple Poisson event counts, the separate exact 95% intervals are {n.poisson_low:.2f}–{n.poisson_high:.2f} and {p.poisson_low:.2f}–{p.poisson_high:.2f}. These intervals cover counting variability only. They do not account for differences between groups, model uncertainty or selection of an alternative fit.

The table uses the archived January 2017 screening approximation. It equates a negative IGRA with susceptibility and an untreated positive result with recent or latent infection in people without HIV. The study enrolled selected groups in 2017–2020. It measured notifications rather than simulated first onsets. There is no adjustment for age, occupation, selection, imperfect tests or variation in individual follow-up.

The archived calculation discards 30 days of both events and person-time and then uses the reported mean follow-up. Including the first 30 days in the follow-up clock and excluding events in those days gave {r.time_included_neg:.2f} and {r.time_included_pos:.2f} in the 0.00240 steady run. Shifting the simulated entry date to mid-2017 gave {r.mid2017_neg:.2f} and {r.mid2017_pos:.2f}. These timing checks do not reconstruct individual risk sets.

## Where concern remains

- **Initial active disease.** The 3,096 untreated people are a flow-based proxy, not a survey count. The model infers 17,948 people on treatment from notifications and a standard course duration. The two numbers share inputs. Agreement is partly imposed. The [2011 WHO estimate for 2010, Table A3.1](https://www.who.int/publications/i/item/9789241564380) was 73,000 (58,000–88,000) across a broader population and disease definition. The [2016 WHO report, p. 19](https://www.afro.who.int/sites/default/files/2017-05/9789241565394-eng.pdf#page=30) explains the uncertainty of indirect prevalence estimates. Check treatment occupancy and unrecognized disease separately before using prevalence in a likelihood.
- **HIV.** The reference reconstructs 661 deaths among people diagnosed with HIV versus 659 used for calibration in 2021–2025. The summed one-year forecasts are about 718. The alternative retains near-universal ART occupancy among diagnosed people. The existing advanced HIV stage and interruption concerns remain.
- **Reactivation.** The screening comparison improves when the model attributes more early historical disease to reactivation. In the 0.00240 steady run, the estimated acquisition coefficient falls to {r.beta_T:.2f} per year. The reactivation decline remains steep at {r.reactivation_decay:.4f} per year. The two national series alone cannot settle this choice.
- **Next test.** Obtain age-specific screening data and align enrollment dates, test definitions and follow-up. Constrain treatment occupancy with independent records. Reserve separate evidence for validation. If replacing the reference, repeat the profiles, bootstrap and other structural tests. Existing bootstrap ranges do not apply to the exploratory alternatives.

## Reproduction

Use the [biological revision at 07531d2](https://github.com/Wasim5620/TB-HIV-Treatment-Korea/tree/07531d2b10f3791e016393b8f181d5c815186839) with its Python requirements. Run the commands below from this diagnostic folder in a fresh interpreter, giving the folder containing Functions, Data and Results. The script works in a temporary copy and adds an accumulator for the annual force of TB infection. It verifies the original central contrast, forecast error and both screening rates before continuing. Repeating the run replaces the diagnostic CSVs beside the script.

     python -B check.py /path/to/unpacked/analysis
     python -B report.py

The files fits.csv and rolling.csv contain the fitted estimates and the one-year predictions. In fits.csv, published_neg and published_pos refer to the archived simulation convention, not the cohort observations. The observed rates and counting intervals are in observed.csv. The summary uses the full refits, so estimates can differ slightly from a profile that holds mortality inputs fixed.
"""
(d/'README.md').write_text(notes,encoding='utf8')
with zipfile.ZipFile(d/'Screening_diagnostic.zip','w',zipfile.ZIP_DEFLATED) as z:
 for item in ['README.md','fits.csv','rolling.csv','observed.csv','check.py','report.py']:z.write(d/item,item)
with zipfile.ZipFile(d/'Screening_diagnostic.zip') as z:assert z.testzip() is None
print(notes[:520]);print('Rates and checks OK')