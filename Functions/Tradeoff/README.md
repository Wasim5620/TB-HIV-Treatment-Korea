# Initial TB reactivation and treatment timing

**How to run this module**

Start in the extracted package root with the [top-level instructions](../../README.md). Run `python -B Functions/repeat_extensions.py ../TBchecks` for verification or `python -B Functions/repeat_extensions.py ../TBextensions --refit` for a new analysis. Choose a new output directory for each command. The runner creates the BioRelease and supplementary working folders. Commands below that assume this layout apply inside that working copy. The archived [results](../../Results/Tradeoff/) are available before any new run.

**The five-mean model at 0.00240 per year gives 27.84 additional first active TB onsets nationally under delayed treatment during ART.** At 0.00175, fixing the initial untreated fraction changes the comparison from 64.66 to 63.92. Raising the reactivation rate accounts for most of the change. The screening comparison favors higher rates, but it cannot determine a unique national rate.

## Results from the 2011–2025 fits

| Free means | Initial rate per year | β_T per year | Fit error | Six rolling forecasts | Negative cohort | Untreated positive cohort | Additional onsets in 2026–2035 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0.00175 | 142.40 | 4.09% | 5.95% | 21.66 | 101.66 | 64.66 |
| 5 | 0.00140 | 178.93 | 4.09% | 5.86% | 27.15 | 88.44 | 87.93 |
| 5 | 0.00175 | 140.15 | 4.14% | 5.94% | 21.25 | 102.17 | 63.92 |
| 5 | 0.00240 | 68.57 | 4.62% | 6.20% | 10.40 | 130.97 | 27.84 |
| 5 | 0.00245 | 63.08 | 4.67% | 6.22% | 9.57 | 133.39 | 25.41 |

The five-mean settings fix the initial untreated share without HIV at 14.71%, using the ratio of mean waiting time to total waiting and treatment time at steady flow. The change concerns the initial level of reactivation. Its decline remains estimated. At 0.00240, early progression accounts for 26.98 additional onsets and later reactivation for 0.86. Only 0.04 occur among people on ART at onset. Each fit also estimates two dispersion parameters.

Cohort rates are per 100,000 person-years. The [Korean screening study](https://doi.org/10.56786/PHWR.2024.17.31.2) recorded 314 and 399 events, corresponding to 9.79 and 121.41. January 2017 modeled cohorts exclude the first 30 days. Screening loss is the root mean square of the two log ratios of simulated to observed rates. The full-series scores at 0.00240 and 0.00245 are almost equal, 0.06857 and 0.06847. Enrollment dates, age, test performance and selection differ. These are indirect checks on active disease rates.

## How much does the choice matter for forecasting?

Using national data through 2021, we selected from 11 rates between 0.00140 and 0.00260. The national likelihood favored the lower edge, 0.00140. Screening favored 0.00240 even when the negative cohort received 25%, 50% or 75% weight. Holding that choice fixed, the respective 2022–2025 errors were **5.058% and 5.069%** with annual refitting, and **8.519% and 8.638%** with all four years projected from 2021. Omitting 2022 reverses the rolling comparison, with screening ahead by 0.395 percentage points. For 2025 alone, reselecting with 2024 data favored 0.00245 by screening. Its error was 2.89% versus 3.71% at 0.00140.

The rolling score divides each forecast residual by the corresponding disease's training mean, then takes the root mean square over diseases and years, expressed as a percentage. The six-year scores cover 2020–2025. Treatment contrasts use the final 2011–2025 calibration, separately from forecast selection.

**This comparison is retrospective.** The screening data extended to 2021 and were published in 2024. The tested grid, structure and fixed inputs were informed by prior work with the full series. Ten refits with all later observations and mortality exposures removed reproduced the corresponding predictions exactly. This verifies the code's timing but leaves uncertainty about selection and generalizability. Four years cannot establish a forecasting advantage. Retain 0.00240 as an exploratory scenario alongside the reference.

## Reproduction

Use the environment from [analysis package](../../README.md). From this directory, replace RELEASE with the path to the extracted release. Without that argument the scripts look for the sibling project folder BioRelease, two levels up.

```sh
python -B tradeoff.py RELEASE
python -B validate.py RELEASE
```

The single-worker scripts use a temporary model copy with one passive counter for the integrated TB force. They verify the six- and five-mean published controls and produce 84 fits, 120 forecast rows and ten truncation checks. [Comparison](../../Results/Tradeoff/comparison.csv) summarizes the full grid. [Selection](../../Results/Tradeoff/selection.csv), [annual selection](../../Results/Tradeoff/annual_selection.csv), [year omission](../../Results/Tradeoff/influence.csv) and [truncated replays](../../Results/Tradeoff/masking.csv) document the forecast checks. [Provenance](../../Results/Tradeoff/provenance.json) records package versions and source file checksums.
