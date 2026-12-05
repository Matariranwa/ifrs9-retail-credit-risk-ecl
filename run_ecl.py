"""Fit and apply an annual logistic default model to the synthetic portfolio."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "age_years", "missed_payments_12m", "debt_service_ratio",
    "credit_utilisation", "unemployment_pct", "auto", "personal",
]
TARGET = "default_next_year"


def fit_pd(history, output):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    train = history.loc[history.outcome_year.between(2015, 2022)]
    model.fit(train[FEATURES], train[TARGET])
    metrics = []
    calibration = []
    for split, years in [("validation", (2023, 2023)), ("test", (2024, 2025))]:
        sample = history.loc[history.outcome_year.between(*years)]
        y = sample[TARGET]
        pd_hat = model.predict_proba(sample[FEATURES])[:, 1]
        metrics.append({
            "split": split, "rows": len(y), "defaults": int(y.sum()),
            "observed_rate": y.mean(), "mean_pd": pd_hat.mean(),
            "auc": roc_auc_score(y, pd_hat), "brier": brier_score_loss(y, pd_hat),
            "log_loss": log_loss(y, pd_hat),
        })
        bands = pd.DataFrame({"pd": pd_hat, "default": y.to_numpy()})
        bands["pd_band"] = pd.cut(pd_hat, [0, .01, .02, .05, .10, .20, .50, 1],
                                 include_lowest=True)
        grouped = bands.groupby("pd_band", observed=True).agg(
            loan_years=("pd", "size"), mean_pd=("pd", "mean"),
            observed_rate=("default", "mean"))
        calibration.append(grouped.reset_index().assign(split=split))
    pd.concat(calibration, ignore_index=True).to_csv(output / "calibration.csv", index=False)
    fitted = model.named_steps["logisticregression"]
    scale = model.named_steps["standardscaler"]
    raw_coef = fitted.coef_[0] / scale.scale_
    raw_intercept = fitted.intercept_[0] - raw_coef @ scale.mean_
    pd.DataFrame({"term": ["intercept", *FEATURES],
                  "raw_scale_coefficient": [raw_intercept, *raw_coef]}).to_csv(
                      output / "coefficients.csv", index=False)
    joblib.dump(model, output / "pd_model.joblib")
    return model, pd.DataFrame(metrics)


def project(model, loans, curve):
    survival = np.ones(len(loans))
    lifetime = np.zeros(len(loans))
    for row in curve.sort_values("year_ahead").itertuples():
        t = row.year_ahead
        inputs = loans[FEATURES].copy()
        inputs["age_years"] += t - 1
        inputs["unemployment_pct"] = row.unemployment_pct
        q = model.predict_proba(inputs)[:, 1]
        q = np.where(loans.remaining_years >= t, q, 0)
        marginal_pd = survival * q
        survival *= 1 - q
        ead = loans.balance * (1 - (t - 1) / loans.remaining_years).clip(lower=0)
        lgd = (loans.lgd_base * row.lgd_multiplier).clip(upper=1)
        loss = marginal_pd * ead * lgd / (1 + loans.eir) ** t
        lifetime += loss
        if t == 1:
            pd_12m, ecl_12m = q, loss.to_numpy()
    return pd_12m, 1 - survival, ecl_12m, lifetime


def origination_proxy(model, loans, macro):
    features = loans[FEATURES].copy()
    features["missed_payments_12m"] = 0
    features["debt_service_ratio"] = loans.origin_dsr
    features["credit_utilisation"] = loans.origin_util
    features["unemployment_pct"] = loans.origination_year.map(macro)
    survival = np.ones(len(loans))
    for t in range(1, int(loans.remaining_years.max()) + 1):
        features["age_years"] = loans.age_years + t - 1
        q = model.predict_proba(features)[:, 1]
        survival *= 1 - np.where(loans.remaining_years >= t, q, 0)
    return 1 - survival


def main():
    data = ROOT / "data"
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    history = pd.read_csv(data / "loan_year_history.csv", usecols=[*FEATURES, TARGET, "outcome_year"])
    loans = pd.read_csv(data / "reporting_portfolio.csv")
    scenarios = pd.read_csv(data / "macro_scenarios.csv")
    macro = pd.read_csv(data / "macro_history.csv").set_index("year").unemployment_pct
    assert loans.loan_id.is_unique
    assert scenarios.groupby("scenario").weight.nunique().eq(1).all()
    assert np.isclose(scenarios.groupby("scenario").weight.first().sum(), 1)
    assert all(list(sorted(g.year_ahead)) == list(range(1, loans.remaining_years.max() + 1))
               for _, g in scenarios.groupby("scenario"))
    model, metrics = fit_pd(history, output)
    del history
    metrics.to_csv(output / "model_metrics.csv", index=False)

    performing = loans.loc[loans.credit_impaired.eq(0)].copy()
    results = performing[["loan_id", "product", "balance"]].copy()
    results[["pd_12m", "lifetime_pd", "ecl_12m", "lifetime_ecl"]] = 0.0
    scenario_details = []
    for name, curve in scenarios.groupby("scenario"):
        weight = curve.weight.iloc[0]
        values = project(model, performing, curve)
        fields = ["pd_12m", "lifetime_pd", "ecl_12m", "lifetime_ecl"]
        detail = pd.DataFrame(dict(zip(fields, values)), index=performing.index)
        results[fields] += weight * detail
        scenario_details.append(detail.assign(loan_id=performing.loan_id, scenario=name, weight=weight))

    results["origination_proxy_lifetime_pd"] = origination_proxy(model, performing, macro)
    # Teaching rule: both a doubling and a rise of at least 3 percentage points.
    prior = results.origination_proxy_lifetime_pd
    sicr = results.lifetime_pd.ge(2 * prior) & (results.lifetime_pd - prior).ge(.03)
    results["stage"] = np.where(sicr, 2, 1)
    results["ecl"] = np.where(sicr, results.lifetime_ecl, results.ecl_12m)
    stage3 = loans.loc[loans.credit_impaired.eq(1)].copy()
    stage3["stage"] = 3
    stage3["ecl"] = stage3.balance * (
        1 - stage3.recovery_fraction / (1 + stage3.eir) ** stage3.recovery_year
    )
    result_columns = ["loan_id", "product", "stage", "balance", "ecl"]
    all_results = pd.concat([results, stage3[result_columns]], ignore_index=True)
    assert len(all_results) == len(loans) and all_results.loan_id.is_unique
    assert np.isfinite(all_results.ecl).all() and all_results.ecl.ge(0).all()
    assert results.lifetime_ecl.ge(results.ecl_12m - 1e-9).all()
    assert results.lifetime_pd.between(0, 1).all()
    assert results.lifetime_pd.ge(results.pd_12m - 1e-9).all()
    all_results.to_csv(output / "loan_ecl.csv", index=False)
    pd.concat(scenario_details, ignore_index=True).to_csv(output / "scenario_ecl.csv", index=False)
    summary = all_results.groupby("stage", as_index=False).agg(
        loans=("loan_id", "size"), balance=("balance", "sum"), ecl=("ecl", "sum")
    )
    summary.to_csv(output / "stage_summary.csv", index=False)
    print(metrics.to_string(index=False, float_format=lambda n: f"{n:.5f}"))
    print(summary.to_string(index=False, float_format=lambda n: f"{n:,.2f}"))
    print(f"Total ECL: {summary.ecl.sum():,.2f}")


if __name__ == "__main__":
    main()
