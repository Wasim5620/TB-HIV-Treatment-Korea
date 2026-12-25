# Korean screening cohort and model sensitivity

**How to run this module**

Start in the extracted package root with the [top-level instructions](../../README.md). Run `python -B Functions/repeat_extensions.py ../TBchecks` for verification or `python -B Functions/repeat_extensions.py ../TBextensions --refit` for a new analysis. Choose a new output directory for each command. The runner creates the BioRelease and supplementary working folders. Commands below that assume this layout apply inside that working copy. The archived [results](../../Results/Screening/) are available before any new run.

**The conclusion depends on how the cohort is defined.** The reference substantially overpredicts disease following a negative test. Increasing the initial reactivation rate and fixing the initial untreated share brings the pooled incidence rates closer to the cohort. Neither national fit represents age-specific risk. The exploratory fit should remain a sensitivity analysis.

## Results for the manuscript

Among Korean screening participants enrolled in 2017, 209 of 724,480 with a negative interferon-gamma release assay (IGRA) and 361 of 85,814 untreated participants with a positive IGRA developed notified TB by April 2021 [1]. These cumulative risks were 28.85 and 420.68 per 100,000 people. A synthetic cohort entering in mid-2017 yielded 78.51 and 348.88 in the reference model. With initial reactivation set to 0.00240 per year and the initial untreated share fixed by steady flow, the corresponding risks were 37.80 and 455.03. This setting was explored after examining the screening data. Among untreated participants with a positive IGRA screened in 2017–2018, two-year risks were 928 per 100,000 below age 35 and 240 per 100,000 at ages 35–64 [1]. Both models pooled ages. Selection into screening, exposure history and the classification of infection limit the use of these results for national calibration.

## Supplementary methods

The 2017 cohort was followed to 30 April 2021 [1]. We compared cumulative risk per 100,000 entrants, allowing for competing mortality and excluding disease within 30 days of testing. For the synthetic comparison we assigned each negative test to the susceptible state. We assigned untreated positive tests to the model’s recent and latent states in proportion to their occupancy among people without HIV. We propagated these cohorts using the annual force of infection, the fitted reactivation trajectory, monthly integration intervals and background mortality. Simulations used five alternative screening dates spanning 2017 because individual enrollment dates were unavailable. Observed notifications and modeled first disease onsets can differ because of reporting delays. The model includes no age or occupational strata and no explicit test errors. These checks assess compatibility under a simplified mapping between tests and states.

## Interpretation for the authors

[Screening tables for Supplementary Figure S15](../../Results/Screening/). The figure notebook generates the plot in the Figures folder.

**Figure.** Panel A compares cumulative risks to April 2021 with a model reference and the exploratory 0.00240 steady-flow analysis. Points are for midyear entry. Colored bars span five entry dates. Panel B gives reported two-year risks aggregated by age among untreated positive participants. Navy intervals in both panels are unadjusted exact binomial intervals and reflect counting uncertainty only. The study is [Kim et al., 2024](https://doi.org/10.56786/PHWR.2024.17.31.2), Table 3 and [Supplementary Table 2](https://pdf.medrang.co.kr/PHWR/2024/017/phwr-17-31-1314-supple.pdf#page=5).

### 1. What the different follow-up windows measure

The study involved selected workers and adolescents and excluded prior active TB and notifications within 30 days of the test. People with HIV could participate. The model approximates the groups with individuals without HIV. The overall screening rate and the 2017-only risk have different denominators, military eligibility rules and follow-up lengths.

| Table 1, 2017–2020 entrants | Negative rate | Untreated positive rate |
|---|---:|---:|
| Observed events per 100,000 person-years | 9.79 | 121.41 |
| Original model convention, January 2017 | 21.66 | 101.66 |
| Reference, follow-up from a mid-2017 test | 20.16 | 95.21 |
| 0.00240 steady flow, follow-up from a mid-2017 test | 9.68 | 122.89 |
| Combined alternative, follow-up from a mid-2017 test | 22.27 | 88.31 |

The original convention discards the first 30 days of events and time, then applies the reported mean exposure. The article states that follow-up began on the test date. The alternative starts the clock at testing while continuing to exclude early events. Both use the reported group-specific mean exposures of 3.34 and 3.44 years as approximate durations. Neither reproduces individual censoring times or the mix of dates within 2017–2020.

| Supplementary Table 2, 2017 entrants | Negative cumulative risk | Untreated positive cumulative risk |
|---|---:|---:|
| Observed per 100,000 people | 28.85 | 420.68 |
| Observed excluding positive-only military entrants | 28.85 | 381.97 |
| Reference, midyear (five-date span) | 78.51 (63.16–94.14) | 348.88 (301.42–398.36) |
| 0.00240 steady flow, midyear (five-date span) | 37.80 (30.37–45.42) | 455.03 (389.38–523.59) |
| Combined alternative, midyear | 86.62 | 322.62 |

The military group accounts for 54 events in 5,441 people and includes positive tests only, according to Supplementary Table 2. Removing them leaves 307 events in 80,373 untreated positive participants. The timing grid tests calendar sensitivity and has no probability interpretation.

### 2. Age and differences between screened populations

In 2017, 55.6% of participants in the negative and untreated-positive groups combined were below age 35. Just 1.37% were at least 65. The supplement gives separate marginal totals for age and IGRA result. It does not give all age-specific negative group denominators and events. This prevents estimating an age-standardized negative rate from the reported tables.

For the 2017–2018 two-year analysis, main Table 3 gives counts in 15 age-by-interferon cells among untreated positive participants. We summed events and participants within age and calculated crude risk. We then weighted the five risks in each age group by the pooled proportion of untreated positive participants in each interferon band. This comparison fixes the distribution of measured interferon levels across ages. It does not adjust for selection, treatment decisions, sex, military eligibility, exposure or occupational differences.

| Age | Events / participants | Crude two-year risk per 100,000 (95% interval) | With common interferon distribution |
|---|---:|---:|---:|
| Under 35 | 204 / 21,987 | 927.82 (805.34–1,063.53) | 1,067.88 |
| 35–64 | 170 / 70,857 | 239.92 (205.24–278.77) | 233.18 |
| 65 or older | 10 / 4,844 | 206.44 (99.04–379.32) | 207.29 |

The risk ratio for under 35 versus 35–64 was 3.87 before and 4.58 after standardizing the interferon distribution. Across five entry dates in 2017–2018 the reference projected 187.00–226.83 per 100,000 untreated positive people. The exploratory fit projected 231.26–275.66. Both provide a single age-pooled risk at each date. These contrasts cannot be used as biological multipliers without resolving differences in participant selection and time since infection.

### 3. How much could the recent-infection mix explain?

A diagnostic held progression, mortality and reactivation inputs fixed and varied only the proportion recently infected at testing. For each age band we solved the two-component mixture of recent and established infection to match the observed two-year risk, correcting for exclusion of the first 30 days. Under the mid-2017 reference, the national infected pool was 1.49% recent. The proportions required for the under-35 and 35–64 groups would be 20.00% and 2.11%. The exploratory 0.00240 model implies 0.77% recent nationally and would require 18.19% among those under 35. These are hypothetical values, with no independent measurement of infection dates. The older group has only ten outcomes. In some scenarios even the modeled long-standing latent risk exceeds the observed older-group point estimate. Such scenarios are marked infeasible for that point estimate alone.

### 4. Implications

Changes to the initial reactivation assumption and starting share reduce the model's estimated national contrast from 64.66 to 27.84 episodes. A closer fit to a selected screening cohort does not establish the true national effect. The best next comparison would separate age, test result, exposure history, enrollment year and care setting, and use a prespecified independent cohort for evaluation. New estimates and uncertainty analyses would be needed if these comparisons alter the reference equations.

## Data and reproduction

1. Kim HW et al. [Tuberculosis risk and efficacy of latent tuberculosis infection treatment among participants of national latent tuberculosis infection screening program](https://doi.org/10.56786/PHWR.2024.17.31.2). Public Health Wkly Rep. 2024;17:1314–1334. See [Tables 1 and 3 and methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12479656/) and [Supplementary Tables 2 and 3, pp. 5–6 and 8](https://pdf.medrang.co.kr/PHWR/2024/017/phwr-17-31-1314-supple.pdf#page=5). Numerical cells were transcribed into inputs/phwr_*.csv. Table 3 and Supplementary Table 2 refer to different analyses with partially overlapping participants. Their denominators cannot be combined. The supplement PDF SHA-256 is bbae785cc822ae39b05f75a610aac0b261f456e7abe0cdd2107e0ba6fcfac555.
2. [Korean study of occupational differences by age](https://pubmed.ncbi.nlm.nih.gov/39500258/) provides additional context. It used related screening data and is not an independent national validation sample.
3. The annual model inputs in inputs/annual.csv are derived from the saved fits in Screening_diagnostic/fits.csv and [reference results](../../Results). The scenario labels reference and combined denote the two specifications in the manuscript. The label steady_mid denotes the exploratory 0.00240 per year setting with the starting untreated fraction fixed. The other steady settings use 0.00175 (steady_reference), 0.00250 (steady_higher) and 0.00255 (steady_upper). The higher fit estimates the starting fraction at an initial rate of 0.00250.

From this folder, with Python, NumPy, pandas, SciPy and Matplotlib installed, run

    python -B screen.py

The script reproduces all results from the included extracts without internet access. To verify the extracts against the original sources, use the release environment, including Numba, and run

    python -B screen.py --release ../../BioRelease --fits ../../Screening_diagnostic/fits.csv

The optional replay stages the original code inside this folder, checks population balance, recomputes all seven contrasts and annual inputs, and checks screening rates against the six earlier fits. It uses the release's extended Model 11 implementation with the additional pathways disabled for all fits except combined. The main script repeats the cumulative risk calculation at 12 and 48 subintervals per year, requiring agreement within 0.02 per 100,000 people. It creates the figure and CSVs in results. It neither estimates parameters nor updates any public model files.
