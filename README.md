# TB and HIV in the Republic of Korea

Open **Manuscript_figures.ipynb** to reproduce the six numerical figures directly from saved results. All plotting code appears in the notebook. It uses NumPy, pandas and Matplotlib and does not load the model library. The included Python functions support a separate numerical replication.

## How to run

Extract the complete folder to a short, writable path. Use an isolated Python environment. From the directory containing this README, run the following commands.

    python -m pip install -r requirements.txt
    python -m jupyter lab

Open the notebook and select **Run All Cells**. Profiles, bootstrap samples and projections are versioned together. Keep the folder names unchanged. The notebook includes previews and writes PNG and vector PDF files to **Figures/**. A new run replaces exports with the same names. Figure 1 was drawn separately in Adobe Illustrator and is outside the scope of this code.

## What is included

| Folder | Contents |
| --- | --- |
| Data | Annual aggregate surveillance and population inputs in Model/data, plus numerical comparison tables in Model/data and FreeSurface/data |
| Functions | Model equations, calibration, rolling forecasts, likelihood profiles, bootstrap, sensitivity analyses, projections and integrity checks |
| Results | Original output tables and contour coordinates for all three model structures. The internal paths follow the analysis archive. |

**SHA256.txt** lists the hashes of all distributed files except the manifest itself. The analysis uses annual national counts and population totals. The package contains no individual participant records.

## Figure guide

The table gives paths under Results/. Each .csv file is named once per figure that uses it.

| Figure | Content | Source tables |
| --- | --- | --- |
| 2 | Historical counts and rolling one-year forecasts | Study/Pairwise/Forecast/{history,rolling}.csv |
| 3 | Acquisition profiles, reactivation and excess onsets | Study/Profiles/Deliverables/{Profile_points,Profile_ranges}.csv, Study/Pairwise/Bootstrap/{bootstrap_all,rank_pairs}.csv and Study/Pairwise/Forecast/summary.csv |
| 4 | Notification rates, benchmark levels and prevention scenarios | Study/Pairwise/Forecast/{history,forecast,summary}.csv |
| S1 | Coefficient estimates and profile support | Model/Results/{summary,support}.csv |
| S2 | Bootstrap refits and excess onsets | Model/Results/bootstrap.csv |
| S3 | Reactivation scenarios with the starting untreated fraction estimated | Model/Results/profiles.csv |

The main figures use the matched seven-fit comparison. Supplementary Figures S1–S3 use the original scenario tables, which include additional specifications and a six-fit bootstrap file. The S2 plot selects four of those fits. The two bootstrap files share draws. Pooling them would duplicate observations.

## Study design

The historical period is 2011–2025. Each of six one-year forecasts for 2020–2025 uses observations through the preceding year. Model errors pool the two series after dividing each residual by the corresponding training-period mean.

| Model | Fixed input in the comparison | Estimated mean parameters |
| --- | --- | ---: |
| 10-free | None | 5 |
| 10-stock | Initial untreated fraction | 4 |
| 11-free | None | 7 |
| 11-korea | Initial reactivation | 6 |
| 12-free | None | 7 |
| 12-korea | Initial reactivation | 6 |
| 12-stock_korea | Initial reactivation and initial untreated fraction | 5 |

Two additional negative binomial sizes are estimated in each specification. The reference model, **12-korea**, starts with a reactivation hazard of 0.00175 per year. The 10-compartment coefficient describes direct progression to active TB. The 11- and 12-compartment coefficients describe acquisition of infection.

For new TB episodes during antiretroviral therapy from 2026, scenario A assumes immediate treatment and B assumes an exponential wait with a median of 22 days. The reference contrast B minus A is 61.51 expected additional onsets during 2026–2035. The corresponding conditional bootstrap percentiles are 56.48 and 65.75. They exclude uncertainty in fixed inputs and future observation noise. Prevention rates in Figure 4 are entries per 100 susceptible person-years.

## Numerical replication

Run the consistency checks from the extracted package root with **python -B Functions/run.py**. To work interactively, use the public interface from the same directory.

    from Functions import Study
    study = Study()
    study.check()
    print(study.summary("12-korea"))
    print(study.profiles("12-korea", parameter="beta_T").head())

To recalculate figure data at the saved estimates in a fresh directory, use the following.

    output = study.reconstruct("NewResults")
    recalculated = Study(results=output)
    print(recalculated.summary())

Reconstruction retains the saved optimizer solutions, bootstrap draws and additional tables outside the figure calculations. The two unrestricted reactivation curves used in S3 are recomputed. The ancillary 12-stock curve in reactivation_full_grid.csv is carried forward because its complete nuisance parameter vectors were unavailable.

To repeat the full statistical fitting pipeline, use **study.refit("NewFullFit", workers=4)** with a new destination. See Functions/run.py for the stage order. This option is computationally expensive. Worker counts apply only to stages that expose the setting. The pipeline starts with reference outputs for cross-checks. Optimizer branches, boundary solutions and adaptive grids may differ across environments. Review convergence and the checks before interpreting a new run. The full optimization was not repeated during packaging.

The Study interface stages the original relative paths in a temporary directory. Use this interface for numerical runs. The internal modules assume that combined layout.

### Numerical precision and rank correlations

The saved rank_pairs.csv reports the original Spearman diagnostics. Initial untreated fractions near the lower bound of 0.005 can differ by about 10⁻¹⁸. Rereading the saved coefficients and ranking them at full floating-point precision changes the tie groups in 23 of 185 correlations, by up to 0.01552 in absolute value. Retaining 16 digits after the decimal point by truncation for this fraction reproduces the archived coefficients to numerical precision. This affects auxiliary correlations involving the initial untreated fraction. The acquisition–reactivation correlation in Figure 3 is unchanged. Reconstruction keeps the archived rank diagnostics.

## Where to find the analyses

- Functions/Model/model.py implements the state equations. The calibration and experiment modules in the same directory handle estimation and specifications. Model/Results/fits.csv in Results contains 273 full and rolling fits. Model/Results/predictions.csv contains 234 held-out predictions.
- Functions/Model/bootstrap.py and Functions/Study/Pairwise/Bootstrap/refits.py implement the paired residual bootstrap. The comparison uses 300 refits for each of the seven calibrations, with common year indices across fits. The random seed is 20261215.
- Study/Profiles/Deliverables in Results contains 54 one-parameter profiles and five fixed inputs. Fixed inputs have no fitted profile. A likelihood ratio of 3.84 is an approximate reference. Boundaries affect interpretation.
- Study/Pairwise/Joint and Study/Pairwise/Likelihood in Results cover the 185 pairs of fitted parameters. Some contours reach a parameter bound. Open ends should remain separate.
- Study/Fixed/Deliverables/Fixed_Models_OAT_PRCC.csv in Results contains one-at-a-time and partial rank correlation analyses. The 10% perturbations start in 2011, except for treatment delay on ART from 2026. Separate analyses examine changes in future transmission only.
- Study/Fixed/indices in Functions and Results covers the annual reproduction indices with coefficients held at the specified year's values. IndexChecks in Functions provides next-generation matrix checks.

## Input provenance

These are author-assembled annual aggregates. No individual participant records are included. The accompanying manuscript gives the detailed source list and model assumptions.

- Korea Disease Control and Prevention Agency (KDCA), [annual TB report](https://tbzero.kdca.go.kr/tbzero/board/boardView.do?boardSeq=9425&leftMenuId=3&paramMenuId=34), tables 1 and 11, and [annual HIV/AIDS report](https://dportal.kdca.go.kr/pot/bbs/BD_selectBbs.do?q_bbsDocNo=20260630103804262&q_bbsSn=1010&q_clsfNo=1), tables 2, 3, 8 and 10. The TB series subtracts foreign-national new cases from all new cases. The provisional 2026 HIV comparison uses the KDCA weekly aggregate recorded in Functions/Model/article.py.
- [KOSIS](https://kosis.kr/visual/nsportalStats/detailContents.do?listId=A&statJipyoId=3647), resident population series DT_1B040A3, and Korean national vital statistics for births and mortality. Annual historical notification rates use the average of adjacent year-end populations.
- [KDCA 2010 notifications](https://www.kdca.go.kr/bbs/eng/193/227778/download.do) inform the stock scenario in Functions/Model/experiment.py. The implied untreated fraction is a proxy for the initial stock.
- [Cho et al.](https://doi.org/10.1136/bmjgh-2021-005953) inform the starting reactivation assumption. The underlying 2011–2019 period overlaps the calibration data. The refitted rates of 0.00140, 0.00175 and 0.00210 per year test transfer of this assumption.
- [Yang et al.](https://doi.org/10.24171/j.phrp.2021.0063) report the symptom-to-treatment delay used as a scenario. That study does not measure the full infectious period or an ART-specific wait. [Suthar et al.](https://doi.org/10.1371/journal.pmed.1001270) inform the ART risk assumption. [Chung et al.](https://doi.org/10.5588/ijtld.25.0756) provide the linked cohort comparison.

## Reproduction check

This notebook was executed from start to finish with Python 3.14.3 and the package versions in requirements.txt. All six PNGs matched the images in the manuscript and Supplementary Information byte for byte. Other library versions may change fonts or antialiasing.
