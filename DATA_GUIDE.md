# Synthetic IFRS 9 ECL practice dataset

Information is simulated. Dates, economic conditions and portfolio characteristics are fictional. Values are in a single generic currency. Annual periods and straight-line amortisation make the exercise tractable.

## Files

- loan_year_history.csv — one row per loan at risk at the start of a year, with a fully observed 12-month label. Rows end at first default or contractual maturity. Observation dates are year-end; outcome_year is the following year. Origination is assumed to occur at year-end. Age is elapsed years at observation.
- reporting_portfolio.csv — an independent reporting snapshot as at 31 December 2025, including performing and credit-impaired loans. It has no future default label.
- macro_history.csv — synthetic historical outcome-year unemployment, in percentage points.
- macro_scenarios.csv — three unemployment and LGD paths across seven future years. The scenario weight is repeated by horizon. Use it once per scenario when weighting the total.
- simulate.py — reproducible generator with a fitted-model smoke test. Requires Python, NumPy, pandas and scikit-learn. Run python data/simulate.py in the project folder to regenerate the data.

## Column guide

| Field | Meaning |
| --- | --- |
| loan_id | Synthetic loan key |
| product, auto, personal | Product and two dummy indicators. Mortgage is the reference category. |
| age_years | Elapsed loan duration |
| missed_payments_12m | Synthetic recent missed-payment count. For age-zero accounts, treat it as prior borrower behaviour. |
| debt_service_ratio, credit_utilisation | Current borrower ratios, as decimals |
| unemployment_pct | Historical panel uses synthetic outcome-year macro conditions as scenario-conditioned covariates. These values are realised, so out-of-time diagnostics using them are conditional backtests. A genuine as-of backtest needs archived forecasts. The reporting file's value is a snapshot and is overwritten by the forecast-specific path during projection. |
| default_next_year | Training label, 1 for first default during the outcome year and 0 otherwise |
| original_balance, balance | Original principal and outstanding principal at reporting date |
| term_years, remaining_years | Original and remaining contractual term |
| eir | Annual effective interest rate as a decimal |
| origin_dsr, origin_util | Origination-level borrower inputs for an optional staging exercise |
| credit_impaired | Synthetic Stage 3 indicator |
| lgd_base, lgd_multiplier | Base LGD and scenario factor. Cap scenario-adjusted LGD at 100%. |
| recovery_fraction, recovery_year | Stage 3 estimated cash recovery as a fraction of closing balance, and its timing. Blank for performing loans. |

## Practice workflow

1. Train a discrete-time logistic model using outcome years 2015–2022, use 2023 for validation and 2024–2025 for testing. A loan may recur across time splits while at risk. For a borrower-independent sensitivity check, hold out whole loan IDs. Exclude loan ID, dates, label and origination year from the feature matrix. Use age, missed payments, debt service ratio, utilisation, unemployment and product indicators.
2. Compare AUC and the average predicted and observed one-year default rates. Then check calibration by PD band and year. The generator prints test metrics for a reference fit.
3. For each reporting loan and scenario, project annual conditional PD q(t) by increasing age and replacing unemployment with the forecast for that year. Hold other borrower features fixed for this exercise. Begin at survival S(0)=1, calculate marginal PD as S(t−1) × q(t), and update survival by multiplying by 1−q(t). End projections at remaining maturity.
4. Take start-of-year EAD as balance × [1−(t−1)/remaining_years], and discount end-of-year loss by (1+EIR)^t. Sum marginal PD × scenario LGD × EAD × discount factor over the appropriate horizon. Calculate both the one-year and lifetime results for each performing loan and weight the resulting ECLs by scenario.
5. For an optional Stage 2 exercise, compare reporting and reconstructed origination default risk over a comparable remaining horizon with an explicit teaching rule. Origination macro data and borrower fields support a simplified reconstruction, but archived origination PD curves and qualitative SICR indicators are not supplied. Do not use the classification threshold of 50% as a staging rule. For the synthetic Stage 3 loans, use balance less the discounted expected recovery under the supplied recovery assumptions.
   
The exercise assumes no prepayment, annual default timing and frozen behavioural predictors. The generator verifies the performing lifetime projection as a smoke test. It does not assign Stage 1 versus Stage 2 or produce booked provisions.
