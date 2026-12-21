# Model assumptions shape the projected impact of tuberculosis treatment delays during antiretroviral therapy in South Korea

[Open the figure notebook](Manuscript_figures.ipynb) · [View the figures](Figures/) · [Browse the saved tables](Results/) · [Check the aggregate inputs](Data/)

This archive reproduces the article and supplementary figures from the saved analyses. All plotting code is in the notebook. Running it requires no model fitting, simulation, individual patient records or downloads of study data.

## Run the notebook

Extract the archive into a separate folder. From that folder, use a clean Python environment and run

```sh
python -m pip install -r requirements.txt
python -m jupyter lab Manuscript_figures.ipynb
```

Choose the environment’s Python kernel and **Restart Kernel and Run All Cells**. The precomputed outputs let you preview the figures before running the notebook. The tested environment used Python 3.14.3. In a working copy, rerunning the notebook replaces the generated files in `Figures/`. Keep `Figures/Figure1.png`, `Figures/Figure1.pdf` and `Figures/Figure1.svg` in place. Figure 1 is supplied as artwork.

The notebook writes 16 numerical figures and draws two supplementary schematics. It checks the schematics against the saved state labels, displays reduced previews and verifies every PNG and PDF. The full-size outputs include vector PDFs and high-resolution PNGs. The three schematics also have editable SVGs.

## Which results produce each figure?

The paths below are relative to [Results](Results/).

| Figure | Content | Source |
|---|---|---|
| 1 | Reference structure with 11 compartments | Supplied artwork in [Figures](Figures/) |
| 2 | Historical fit and six one-year forecasts | Model9, Model10 and Model11 |
| 3 | Transmission profiles and perturbations | Model9, Model10 and Model11 |
| 4 | Projected national treatment differences and notification benchmarks | Model9, Model10, Model11 and Assessment |
| S1 | Initial reactivation and treatment projections | Model10 and Model11 |
| S2, S3 | Nine- and ten-compartment schematics | Drawing instructions in the notebook, checked against each model’s strata.csv |
| S4, S6, S8 | Parameter profiles | Model9, Model10 and Model11 |
| S5, S7, S9, S10–S12 | One-at-a-time changes and partial rank correlations | Each model’s sensitivity.csv |
| S13 | Alternative biological and care assumptions | Robustness/cases.csv and Robustness/indices.csv |
| S14 | Reactivation profile with the starting untreated share fixed | Inference/reactivation.csv |
| S15 | Screening dates and age-specific risk | Screening/observed_2017_risks.csv, simulated_2017_risks.csv, observed_two_year_age.csv and simulated_two_year_risks.csv |

## Reading the comparison

The model fits use Korean national observations for 2011–2025. For new tuberculosis (TB) during antiretroviral therapy (ART), A starts TB treatment at the modeled decision point and B adds a waiting time with a 22-day median. The outcome is B minus A in **first TB episodes nationwide during 2026–2035**, including subsequent transmission. Counts are model expectations. They extend beyond the people on ART at disease onset.

| Model 11 assumptions | Extra episodes | Conditional 95% bootstrap range |
|---|---:|---:|
| Reference, initial reactivation 0.00175/year | 64.66 | 59.51–68.91 |
| Initial untreated share fixed, reactivation 0.00240/year | 27.84 | 23.05–32.73 |
| Revised care, reactivation 0.00175/year | 40.63 | 37.80–43.11 |
| Revised care, reactivation 0.00240/year | 17.76 | 14.71–20.86 |

Each row uses 300 paired residual block bootstrap refits conditional on that row’s assumptions. The spreads across rows reflect different assumptions. The revised care scenarios include time before recognition, ART interruption and return, and annual mortality during TB treatment. The **combined** case in Figure S13 also changes progression and reactivation assumptions and gives 40.71 extra episodes. It is separate from both revised care rows.

The higher reactivation scenario was explored after examining pooled screening rates. Its initial rate exceeds the nominal national profile range with the starting untreated share fixed. Neither national fit represents age-specific risk. The screening comparison illustrates uncertainty about the national effect size.

## Additional tables and data sources

- [Assessment](Results/Assessment/) compares model structures. [State checks](Results/State_checks/README.md) describes the parameter and population checks, including the distinction between January snapshots and annual events.
- [Inference](Results/Inference/) contains the five-parameter fit, reactivation scan, conditional profiles, bootstrap refits and screening comparisons. [Care](Results/Care/) includes separate [bootstrap](Results/Care/Bootstrap/) and [profile](Results/Care/Profiles/) results. The labels `care_175` and `care_240` refer to initial reactivation rates of 0.00175 and 0.00240 per year.
- [Screening_diagnostic](Results/Screening_diagnostic/) contains six exploratory fits and rolling forecasts. [Tradeoff](Results/Tradeoff/) compares fits and forecast selection. Its provenance file records hashes of earlier analysis files. Those paths are historical metadata and are never accessed by the notebook.
- [National inputs](Data/Model11/) include [TB notifications](https://www.kdca.go.kr/bbs/eng/193/227778/download.do), [HIV surveillance](https://dportal.kdca.go.kr/pot/bbs/BD_selectBbs.do?q_bbsDocNo=20260630103804262&q_bbsSn=1010&q_clsfNo=1) and [KOSIS](https://kosis.kr) population table DT_1B040A3. The study uses common national series across models. [Comparator values](Data/Robustness/comparators.csv) give units and sources.
- [Screening inputs](Data/Screening/) contain aggregate counts from [Kim et al., 2024](https://doi.org/10.56786/PHWR.2024.17.31.2) and its [supplement](https://pdf.medrang.co.kr/PHWR/2024/017/phwr-17-31-1314-supple.pdf). The annual.csv file in that folder contains model-derived inputs to the cohort comparisons. [Pooled screening rates](Data/Screening_diagnostic/observed.csv) use person-years. Figure S15 displays cumulative risks per 100,000 participants.
- [Care inputs](Data/Care/inputs.csv) use [linked treatment cohort outcomes](https://pmc.ncbi.nlm.nih.gov/articles/PMC12884042/), the [2023 KDCA report](https://doi.org/10.56786/PHWR.2025.18.20.1), [2024 treatment outcomes](https://www.kha.or.kr/kha_home/notice_view.do?articleNo=47251&attachNo=426052&mode=download#page=74) and [administrative ART indicators](https://www.kdca.go.kr/kdca/3426/subview.do). The 2022 fraction is approximate. The last available treatment mortality fraction is carried forward in the care scenarios.

[SHA256.txt](SHA256.txt) lists the original file hashes. Verify them before saving the notebook or regenerating figures. Rendering metadata and file bytes may change with software or export dates.
