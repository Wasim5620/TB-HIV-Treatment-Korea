# Model 11 and the assumptions about TB and HIV care

Delay increases the projected number of first national TB episodes in all 29 fits. Its size depends strongly on the duration and relative infectiousness assigned to unrecognized disease. Changing the fraction dying during TB treatment has a much smaller effect on the difference, although the number of deaths changes markedly. These checks provide no basis for selecting a single new clinical estimate.

## First TB episodes nationwide, 2026–2035

The rates 1.75 and 2.40 mean initial reactivation per 1,000 person-years. A and B differ only in treatment of TB arising during ART. B adds a wait. In A, immediate treatment occurs at the modeled decision point, which moves from onset to recognition when an earlier phase is included.

| Fit | Fit error | Rolling error | TB coefficient per year | A | B | Extra B − A |
|---|---:|---:|---:|---:|---:|---:|
| Archived reference | 4.09% | — | 142.40 | 72,874.49 | 72,939.14 | 64.66 |
| Steady 1.75 | 4.14% | 5.94% | 140.15 | 73,650.49 | 73,714.40 | 63.92 |
| Steady 2.40 | 4.62% | 6.20% | 68.57 | 77,132.04 | 77,159.88 | 27.84 |
| Care 1.75 | 4.10% | 5.88% | 95.24 | 73,492.70 | 73,533.33 | 40.63 |
| Care 2.40 | 4.57% | 6.13% | 46.63 | 77,052.56 | 77,070.32 | 17.76 |
| Combined comparison | 4.15% | — | 107.66 | 87,676.53 | 87,717.25 | 40.71 |
| Combined with annual mortality | 4.15% | 5.89% | 107.68 | 87,689.72 | 87,730.48 | 40.75 |

The archived reference and combined comparison reproduce the corresponding released fits. Their rolling errors were not recomputed here. Steady entry fixes the untreated share, leaving five fitted mean parameters and two dispersion parameters. Care adds annual TB treatment death fractions, interruptions at 0.05 per ART-year with return at 1 per year, and a 30-day mean earlier phase at half infectiousness. All other reference inputs are retained. The combined comparison additionally changes progression, reactivation and the starting advanced HIV distribution, and estimates the starting untreated share. The combined comparison with annual mortality changes only the treatment mortality schedule.

## Patient counts and treatment outcomes

| Fit | Earlier + waiting at entry | Earlier + waiting at end 2025 | ART in 2021 | ART in 2025 | Deaths per 100 exits in 2021 | Deaths during TB treatment in A, 2026–35 |
|---|---:|---:|---:|---:|---:|---:|
| Archived reference | 0 + 2,845 | 0 + 1,016 | 98.85% | 99.77% | 5.82 | 4,525 |
| Steady 1.75 | 0 + 3,096 | 0 + 1,021 | 98.85% | 99.77% | 5.82 | 4,570 |
| Steady 2.40 | 0 + 3,096 | 0 + 1,041 | 98.85% | 99.77% | 5.82 | 4,768 |
| Care 1.75 | 2,926 + 3,096 | 961 + 1,028 | 94.41% | 95.19% | 15.33 | 12,904 |
| Care 2.40 | 2,926 + 3,096 | 980 + 1,048 | 94.41% | 95.19% | 15.33 | 13,468 |
| Combined comparison | 2,275 + 2,406 | 989 + 1,056 | 94.41% | 95.19% | 5.82 | 5,338 |
| Combined with annual mortality | 2,274 + 2,406 | 989 + 1,056 | 94.41% | 95.19% | 15.33 | 15,001 |

The 2021 administrative ART indicator was 95.5%. It uses prescription claims and differs from simulated point occupancy among people diagnosed with HIV. The death fraction among Korean drug-susceptible TB patients was 15.3% in 2021. In the calendar alternatives the death fraction informs the equations directly. Close agreement with that input is expected. Simulations track exits by calendar year, whereas the source tracks outcomes by registration cohort. The mortality comparison does not establish an age-specific fit or validate deaths caused by TB.

## What drives the difference?

All rows below use the same steady starting rule. The separate changes are relative to the first row. The duration and interruption alternatives after the care row modify that row.

| Change | Extra at 1.75 | Extra at 2.40 |
|---|---:|---:|
| Steady entry | 63.92 | 27.84 |
| Annual treatment mortality only | 63.97 | 27.86 |
| Interruption and return only | 60.88 | 26.49 |
| 30-day earlier phase only | 42.79 | 18.74 |
| All three care changes | 40.63 | 17.76 |
| 60-day earlier phase | 30.14 | 13.26 |
| 90-day earlier phase | 23.73 | 10.51 |
| Earlier phase without infectiousness | 59.55 | 26.10 |
| Earlier phase at full infectiousness | 30.84 | 13.46 |
| Interruption 0.02 per ART-year | 41.93 | 18.35 |
| Mean gap 0.5 years | 41.61 | 18.20 |
| Mean gap 2 years | 38.91 | 17.00 |

## Clinical comparisons outside the likelihood

| Fit | After negative screen | Untreated positive screen | HIV at first TB onset | 2035 TB index |
|---|---:|---:|---:|---:|
| Korean comparator | 9.80 | 121.40 | 0.249% | — |
| Archived reference | 21.66 | 101.66 | 0.227% | 0.882 |
| Steady 1.75 | 21.25 | 102.17 | 0.227% | 0.876 |
| Steady 2.40 | 10.40 | 130.97 | 0.234% | 0.515 |
| Care 1.75 | 21.35 | 102.02 | 0.232% | 0.873 |
| Care 2.40 | 10.45 | 130.86 | 0.239% | 0.514 |
| Combined comparison | 23.97 | 94.43 | 0.173% | 1.100 |
| Combined with annual mortality | 23.98 | 94.41 | 0.173% | 1.100 |

Higher initial reactivation brings the two screening rates closer to the observed cohort values while worsening the historical and rolling scores. This comparison cannot validate 2.40 as a new population parameter if its choice was informed by these screening results. The comparison of negative and untreated positive groups is sensitive to cohort composition.

The [screening rates](https://doi.org/10.56786/PHWR.2024.17.31.2) are first disease events per 100,000 person-years. Synthetic cohorts begin January 2017 and exclude the first 30 days. We use the released denominator and follow-up conventions. The groups lack matching for age, recruitment and test misclassification. The [Korean registry linkage](https://pubmed.ncbi.nlm.nih.gov/42538626/) records HIV among all TB registrations in 2011–22. The same source informed an initial overlap assumption. The model counts HIV present at first onset, including undiagnosed people. The frozen index describes a disease-free setting using 2035 rates.

In each fit the 24- and 48-step simulations agreed on the treatment difference to within 2.41e-09 episode at the largest observed absolute discrepancy. Conditional bootstrap checks for Care 1.75 and Care 2.40 are reported [separately](../Bootstrap/README.md). No profiles were recomputed here. Do not transfer the intervals from one scenario to another.
