# Calendar TB mortality, ART continuity and recognition delay

**How to run this module**

Start in the extracted package root with the [top-level instructions](../../README.md). Run `python -B Functions/repeat_extensions.py ../TBchecks` for verification or `python -B Functions/repeat_extensions.py ../TBextensions --refit` for a new analysis. Choose a new output directory for each command. The runner creates the BioRelease and supplementary working folders. Commands below that assume this layout apply inside that working copy. The archived [results](../../Results/Care/) are available before any new run.

See [Results/Review.md](../../Results/Care/Review.md) for the numerical comparison. This is an independent local sensitivity exercise for the revised 11-compartment model. Every fit uses the same Korean TB and HIV observations. None of these files replaces the manuscript, the released reference or the combined fit. The calculations preserve all 11 clinical states.

## Reproduction

Use the Python environment in the [analysis package](../../README.md). Set the release path to the directory containing Functions, Data and Results. The default is the BioRelease directory two levels above this folder. Run from this folder with assertions enabled. Each command below writes into the new folder named Repeat. The supplied numerical outputs are in Results.

```
python -B run_care.py --root "path/to/release" --out Repeat
python -B cross_checks.py --root "path/to/release" --out Repeat
python -B make_review.py --out Repeat
```

The scripts run on one worker. The first copies the necessary release modules and data to a temporary directory and gives the integrator one parameter vector per calendar year. Only the death fraction during TB treatment without HIV changes between those vectors. Other care assumptions use existing inputs. The copy is discarded after execution. The replay script uses the same temporary patch and the released screening calculation. The scripts leave the release unchanged.

- **fits.csv** gives 29 full-sample refits, including the archived reference and combined settings as checks. The full-sample optimizer uses the released starts and mortality update. Steady entry fixes the untreated fraction. The free variants estimate it. The cumulative outcome is the difference between B and A in all first episodes during 2026–2035.
- **rolling.csv** gives six retrospective one-year refits for each of five selected specifications. The model fits mortality and observations through the end of each training period. Projected mortality during TB treatment carries forward the last training-year fraction. The mortality schedule comes from retrospective cohort studies whose results became available later. Scores describe retrospective performance, without accounting for publication lags. The delayed policy begins only in 2026.
- **states.csv** gives January counts under each clinical label and separate totals before recognition, after recognition while awaiting treatment and during treatment. January 2026 is the end of 2025. A and B begin from the same stock. The two untreated phases sum to I_T plus I_TH.
- **annual.csv** reports all model flows and clinical comparators. Death fractions use all-cause deaths during care divided by treatment exits. National totals of deaths by cause require a different analysis. HIV deaths here are all-cause deaths among people with diagnosed HIV.
- **inputs.csv** contains the Korean cohort denominators, deaths, calculated fractions and observed administrative ART indicators. The 2022 percentage is reconstructed from rounded published rates and has no count denominator here.
- **cross_checks.csv** reports first-disease incidence for synthetic screening groups, the HIV share among TB onsets, and frozen disease-free indices. Those quantities do not enter the fit.

## What is fixed or assumed

The new care specification retains the reference HIV multiplier of 12 for both TB progression paths, the 0.35 ART multiplier, the declining aggregate reactivation hazard and the original HIV stage initialization. Two assumed initial reactivation rates are 0.00175 and 0.00240 per year. The first is a transfer from [a Korean model](https://doi.org/10.1136/bmjgh-2021-005953). The higher value is a sensitivity scenario. The combined comparison uses the separate settings from the release, including a persistent reactivation component and different early progression risk.

**Entry.** The 2010 flow of 35,627 new notifications among Korean nationals and an assumed 184-day course imply 17,947.62 receiving treatment. If g denotes assumed mean days before recognition, the post-recognition treatment wait has mean w = 22 / ln(2) = 31.74 days. The steady untreated share without HIV is (g + w) / (184 + g + w). The code splits the stock proportionally between g and w, consistently including the 60 assumed concurrent TB–HIV cases once. Initial untreated totals therefore equal 35,627 × (g + w) / 365.25. These are approximate flow-duration calculations. Competing risks, abrupt trends, unreported episodes, treatment exits followed by retreatment and delayed notification can invalidate the steady assumption. The [2010 notification source](https://www.kdca.go.kr/bbs/eng/193/227778/download.do) does not measure point prevalence. The [Korean course-duration study](https://doi.org/10.1186/s12879-026-13388-2) reports a mean close to 184 days for successful standard courses only.

**Recognition.** A [Korean study](https://doi.org/10.24171/j.phrp.2021.0063) reported a 22-day median from symptom onset to treatment in 2017–2019. This interval is used as a proxy for time after recognition in both policies. Its transfer to ART recipients remains uncertain. Before recognition, the care case assumes a 30-day mean with half the subsequent infectiousness. A [registry cohort](https://doi.org/10.3389/fpubh.2023.1275125) found 37.1% of enrolled pulmonary cases were asymptomatic at diagnosis. That finding motivates testing recognition delays but provides neither the duration nor the transmission weight. Alternative means of 60 or 90 days and weights of zero or one are scenarios. Treatment under A starts at recognition for those already on ART at onset who continue ART. Interrupting ART while waiting for recognition removes that eligibility. In B the usual wait follows recognition. Patients already waiting on 1 January 2026 keep their scheduled route in both arms. The scenarios have no direct measurement of asymptomatic case-finding or subclinical prevalence.

**ART.** The care case assumes an interruption rate of 0.05 per ART-year and return at 1 per year. The alternatives change the rate to 0.02 or the mean gap to 0.5 or 2 years. The [Korean HIV/AIDS cohort](https://pubmed.ncbi.nlm.nih.gov/36864764/) classified absences from clinic over one year as loss to follow-up. This definition cannot identify medication interruption or return hazards. [KDCA's 2017–2021 indicator](https://www.kdca.go.kr/kdca/3426/subview.do) counts eligible claims with an ART prescription through June of the next year among living diagnosed people. We compare its percentages with end-of-year ART occupancy for scale. Different time windows, denominators and data revisions preclude formal matching. Neither measure establishes viral suppression.

**TB deaths.** The calendar stress uses the annual all-cause death fraction among patients treated for drug-susceptible TB as an exit fraction for people without HIV. The 15% assumption for those with HIV and the failure fractions are unchanged. Introducing the higher death probability reduces the probability of successful resolution by the same amount. Course duration stays fixed. These series provide a sensitivity schedule only. Age, repeat episodes, nationality, HIV status, drug resistance, coding and the lag from registration to exit differ.

- 2011–2021 use [Jeong et al., Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC12884042/#t3-epih-2025071) with annual death counts divided by the drug-susceptible treatment cohort totals.
- 2022 is approximately 16.9%, calculated from the [2023 KDCA report](https://doi.org/10.56786/PHWR.2025.18.20.1) as the published 16.7% plus the 0.2 percentage point decline. For 2023 the exact fraction is 3,126 / 18,715.
- 2024 uses 2,816 / 17,228 from [KDCA's 2025 annual report, Table 16](https://www.kha.or.kr/kha_home/notice_view.do?articleNo=47251&attachNo=426052&mode=download#page=74). [Report notes](https://walking.kha.or.kr/kha_home/notice_list.do?articleNo=47251&attachNo=426053&mode=download#page=17) specify that deaths during treatment include foreign nationals and differ from TB cause-of-death statistics. The model carries the 2024 fraction forward through 2035. No annual treatment outcome for 2025 was imputed as observed.

An annual rate entered in the model cannot independently validate the same output. A stronger assessment would use separate treatment start and exit dates, a matched case definition and age-specific outcome information. No treatment effect interval from the previous fits applies automatically to these models.


The [conditional bootstrap study](Bootstrap/README.md) covers the two care fits with the duration-based starting fraction. Its 600 refits are separate from the 29 original fits and 30 rolling forecasts.
