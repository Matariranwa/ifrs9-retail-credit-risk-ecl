# IFRS 9 Expected Credit Loss Modelling for Retail Loans

**Status: Pending.** The synthetic dataset and reproducible logistic regression baseline are available. Remaining work includes PD calibration by product and sensitivity testing of macroeconomic scenarios and staging assumptions.

The two loan-level CSVs are generated locally from the fixed-seed simulation before training. The macroeconomic input CSVs and simulator are included in this repository.

## Run it in VS Code on Windows

1. Clone this repository and open the project folder using **File → Open Folder**. Check that Explorer shows run_ecl.py, requirements.txt and data.
2. Open **Terminal → New Terminal**. In PowerShell, run these commands one at a time. Install Python 3.12 first if the Windows Python launcher cannot find it.

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe data/simulate.py
.\.venv\Scripts\python.exe run_ecl.py
```

3. Open outputs/stage_summary.csv in Excel and reconcile the counts and totals below. To debug in VS Code with the Python extension, choose **Python: Select Interpreter** and select .venv.

## Follow the calculation in the code

1. fit_pd uses 2015–2022 to fit the standardisation and logistic regression. It checks 2023 validation and 2024–2025 test data. Each row predicts first default in the next year conditional on survival to the observation date. The same loan may appear in different years. The checks use realised unemployment, so they measure performance conditional on observed macroeconomic conditions.
2. project increases age annually and substitutes the scenario unemployment path. Other behavioural features remain fixed. Each period’s contribution is survival to the start of the year × conditional PD × beginning-of-year EAD × scenario LGD × discount factor. EAD amortises on a straight-line basis. Stage assignment occurs once at reporting date.
3. The illustrative SICR rule puts a performing loan in Stage 2 when its scenario-weighted lifetime PD both doubles relative to the origination proxy and rises by at least 3 percentage points. Both projections cover the same remaining term at the same attained ages. The proxy uses origination debt-service and utilisation ratios, zero missed payments and origination-year unemployment held constant. This reconstructed benchmark and its thresholds are teaching assumptions. Stage 1 uses 12-month ECL and Stage 2 uses lifetime ECL.
4. For Stage 3, the model subtracts discounted expected recovery from the reporting balance. The simulation supplies one recovery cash flow per credit-impaired loan.

## Files produced

| File | Use |
| --- | --- |
| model_metrics.csv | AUC, Brier score, log loss and observed versus predicted default rates |
| calibration.csv | Compare predicted and observed default rates by PD band |
| coefficients.csv | Translate the fitted coefficients back to the original feature units |
| pd_model.joblib | Reload the fitted scaler and logistic model in the same environment |
| scenario_ecl.csv | Compare performing-loan PDs and ECL across scenarios before weighting |
| loan_ecl.csv | Inspect weighted PDs, ECL and assigned stage by loan |
| stage_summary.csv | Reconcile counts, balances and ECL by stage |

## Reference totals

| Stage | Loans | ECL |
| --- | ---: | ---: |
| 1 | 40,638 | 10,462,704.22 |
| 2 | 8,119 | 7,524,657.58 |
| 3 | 1,243 | 15,695,240.30 |
| Total | 50,000 | 33,682,602.09 |

Test AUC is approximately 0.69629. The observed test default rate is 5.24% and the mean predicted PD is 5.20%. Small numerical differences across operating systems are possible. See DATA_GUIDE.md for the original simulation design and column definitions.
