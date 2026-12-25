"""Write the short review from the result tables. Run after cross_checks.py."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
pa=argparse.ArgumentParser()
pa.add_argument('--out',type=Path,default=HERE/'Results')
out=pa.parse_args().out
fits=pd.read_csv(out/'fits.csv').set_index('case')
calendar=pd.read_csv(out/'annual.csv')
cross=pd.read_csv(out/'cross_checks.csv').query("screen_start==2017").set_index('case')
roll=pd.read_csv(out/'rolling.csv')
assert len(fits)==29 and len(cross)==29 and len(roll)==30
main=['reference','steady_175','steady_240','care_175','care_240','combined_release','combined_dated']
nm=['Published reference','Steady 1.75','Steady 2.40','Care 1.75','Care 2.40','Combined comparison','Combined with annual mortality']
nm[0]='Archived reference'
note="""# Model 11 and the assumptions about TB and HIV care

Delay increases the projected number of first national TB episodes in all 29 fits. Its size depends strongly on the duration and relative infectiousness assigned to unrecognized disease. Changing the fraction dying during TB treatment has a much smaller effect on the difference, although the number of deaths changes markedly. These checks provide no basis for selecting a single new clinical estimate.

## First TB episodes nationwide, 2026–2035

The rates 1.75 and 2.40 mean initial reactivation per 1,000 person-years. A and B differ only in treatment of TB arising during ART. B adds a wait. In A, immediate treatment occurs at the modeled decision point, which moves from onset to recognition when an earlier phase is included.

| Fit | Fit error | Rolling error | TB coefficient per year | A | B | Extra B − A |
|---|---:|---:|---:|---:|---:|---:|
"""
for k,label in zip(main,nm):
 r=fits.loc[k]
 rolltext=f'{r.rolling_pct:.2f}%' if np.isfinite(r.rolling_pct) else '—'
 note+=f'| {label} | {r.fit_pct:.2f}% | {rolltext} | {r.beta_T:.2f} | {r.cum_A:,.2f} | {r.cum_B:,.2f} | {r.extra:.2f} |\n'
note+="""
The archived reference and combined comparison reproduce the corresponding released fits. Their rolling errors were not recomputed here. Steady entry fixes the untreated share, leaving five fitted mean parameters and two dispersion parameters. Care adds annual TB treatment death fractions, interruptions at 0.05 per ART-year with return at 1 per year, and a 30-day mean earlier phase at half infectiousness. All other reference inputs are retained. The combined comparison additionally changes progression, reactivation and the starting advanced HIV distribution, and estimates the starting untreated share. The combined comparison with annual mortality changes only the treatment mortality schedule.

## Patient counts and treatment outcomes

| Fit | Earlier + waiting at entry | Earlier + waiting at end 2025 | ART in 2021 | ART in 2025 | Deaths per 100 exits in 2021 | Deaths during TB treatment in A, 2026–35 |
|---|---:|---:|---:|---:|---:|---:|
"""
for k,label in zip(main,nm):
 r=fits.loc[k]
 note+=f'| {label} | {r.initial_before:,.0f} + {r.initial_after:,.0f} | {r.before_2025:,.0f} + {r.after_2025:,.0f} | {r.ART_2021:.2f}% | {r.ART_2025:.2f}% | {r.exit_death_pct_2021:.2f} | {r.care_deaths_A:,.0f} |\n'
note+="""
The 2021 administrative ART indicator was 95.5%. It uses prescription claims and differs from simulated point occupancy among people diagnosed with HIV. The death fraction among Korean drug-susceptible TB patients was 15.3% in 2021. In the calendar alternatives the death fraction informs the equations directly. Close agreement with that input is expected. Simulations track exits by calendar year, whereas the source tracks outcomes by registration cohort. The mortality comparison does not establish an age-specific fit or validate deaths caused by TB.

## What drives the difference?

All rows below use the same steady starting rule. The separate changes are relative to the first row. The duration and interruption alternatives after the care row modify that row.

| Change | Extra at 1.75 | Extra at 2.40 |
|---|---:|---:|
"""
for k,v in [('steady','Steady entry'),('mortality','Annual treatment mortality only'),('ART','Interruption and return only'),('recognition','30-day earlier phase only'),('care','All three care changes'),('care_60d','60-day earlier phase'),('care_90d','90-day earlier phase'),('care_zero_early_weight','Earlier phase without infectiousness'),('care_full_early_weight','Earlier phase at full infectiousness'),('care_ART2','Interruption 0.02 per ART-year'),('care_fast_return','Mean gap 0.5 years'),('care_slow_return','Mean gap 2 years')]:
 note+=f'| {v} | {fits.loc[k+"_175"].extra:.2f} | {fits.loc[k+"_240"].extra:.2f} |\n'
note+="""
## Clinical comparisons outside the likelihood

| Fit | After negative screen | Untreated positive screen | HIV at first TB onset | 2035 TB index |
|---|---:|---:|---:|---:|
| Korean comparator | 9.80 | 121.40 | 0.249% | — |
"""
for k,label in zip(main,nm):
 v=cross.loc[k]
 note+=f'| {label} | {v.negative:.2f} | {v.untreated_positive:.2f} | {v.HIV_pct_of_first:.3f}% | {v.TB_index_2035:.3f} |\n'
gap=(fits.extra-fits.estimated_extra_at48).abs().max()
note+=f"""
Higher initial reactivation brings the two screening rates closer to the observed cohort values while worsening the historical and rolling scores. This comparison cannot validate 2.40 as a new population parameter if its choice was informed by these screening results. The comparison of negative and untreated positive groups is sensitive to cohort composition.\n\nThe [screening rates](https://doi.org/10.56786/PHWR.2024.17.31.2) are first disease events per 100,000 person-years. Synthetic cohorts begin January 2017 and exclude the first 30 days. We use the released denominator and follow-up conventions. The groups lack matching for age, recruitment and test misclassification. The [Korean registry linkage](https://pubmed.ncbi.nlm.nih.gov/42538626/) records HIV among all TB registrations in 2011–22. The same source informed an initial overlap assumption. The model counts HIV present at first onset, including undiagnosed people. The frozen index describes a disease-free setting using 2035 rates.

In each fit the 24- and 48-step simulations agreed on the treatment difference to within {gap:.3g} episode at the largest observed absolute discrepancy. Conditional bootstrap checks for Care 1.75 and Care 2.40 are reported [separately](../Bootstrap/README.md). No profiles were recomputed here. Do not transfer the intervals from one scenario to another.
"""
(out/'Review.md').write_text(note,encoding='utf8')
print(note)

