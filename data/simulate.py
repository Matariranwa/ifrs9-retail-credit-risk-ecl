from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

rng = np.random.default_rng(20261205)
root = Path(__file__).resolve().parent
features = ['age_years', 'missed_payments_12m', 'debt_service_ratio',
            'credit_utilisation', 'unemployment_pct', 'auto', 'personal']
history = pd.DataFrame({
    'year': range(2015, 2026),
    'unemployment_pct': [6.8, 7.4, 7.1, 6.5, 6.1, 9.8, 8.7, 7.2, 6.4, 7.6, 8.0],
})
macro = dict(zip(history.year, history.unemployment_pct))

def make_loans(n, first_id, year):
    products = rng.choice(['Mortgage', 'Auto', 'Personal'], n, p=[.25,.35,.40])
    principal = rng.lognormal(np.log(np.select([products=='Mortgage', products=='Auto'],
                                               [95000,22000], default=6500)), .45)
    return pd.DataFrame({
        'loan_id': np.arange(first_id, first_id+n), 'origination_year':year,
        'product':products, 'original_balance':principal.round(2),
        'term_years':rng.integers(3,8,n), 'eir':rng.uniform(.06,.18,n).round(5),
        'origin_dsr':rng.uniform(.12,.55,n), 'origin_util':rng.beta(2,3,n),
        'risk':rng.normal(0,1,n),
    })

def observe(loans, age, unemployment):
    x = loans.copy()
    x['age_years'] = age
    x['missed_payments_12m'] = rng.poisson(np.exp(-1.5 + .55*x.risk + .08*(unemployment-7)))
    x['debt_service_ratio'] = (x.origin_dsr + .025*age + rng.normal(0,.035,len(x))).clip(.03,.95).round(4)
    x['credit_utilisation'] = (x.origin_util + rng.normal(0,.09,len(x))).clip(0,1).round(4)
    x['unemployment_pct'] = unemployment
    x['auto'] = (x['product']=='Auto').astype(int)
    x['personal'] = (x['product']=='Personal').astype(int)
    return x

def hazard(x):
    z = (-5.7 + .09*x.age_years + .62*x.missed_payments_12m + 2.6*x.debt_service_ratio
         + 1.65*x.credit_utilisation + .25*(x.unemployment_pct-7)
         + .28*x.auto + .65*x.personal + .25*x.risk)
    return 1/(1+np.exp(-z))

active = pd.DataFrame()
parts = []
for year in macro:
    cohort = make_loans(22000, 1+(year-2015)*22000, year)
    active = pd.concat([active,cohort], ignore_index=True)
    age = year-active.origination_year
    x = observe(active, age, macro[year])
    x['observation_date'] = f'{year-1}-12-31'
    x['outcome_year'] = year
    x['default_next_year'] = (rng.random(len(x)) < hazard(x)).astype(int)
    parts.append(x[['loan_id','product','origination_year','observation_date','outcome_year',
                    *features,'default_next_year']])
    active = active.loc[(x.default_next_year==0) & (age+1 < active.term_years)]

panel = pd.concat(parts, ignore_index=True)
panel['origination_year'] -= 1
# Independent synthetic reporting portfolio.
loans = make_loans(50000, 900001, np.zeros(50000,dtype=int))
age = np.floor(rng.random(len(loans))*loans.term_years).astype(int)
loans['origination_year'] = 2026-age
x = observe(loans, age, macro[2025])
x['remaining_years'] = x.term_years-age
x['reporting_date'] = '2025-12-31'
x['balance'] = (x.original_balance*x.remaining_years/x.term_years).round(2)
x['credit_impaired'] = (rng.random(len(x)) < np.clip(.009 + .055*x.missed_payments_12m,0,.65)).astype(int)
x['lgd_base'] = np.select([x['product']=='Mortgage',x['product']=='Auto'],[.25,.43],default=.70)
x['recovery_fraction'] = np.where(x.credit_impaired, (1-x.lgd_base)*.85, np.nan)
x['recovery_year'] = np.where(x.credit_impaired, 2, np.nan)
x['origination_year'] -= 1
portfolio = x[['loan_id','reporting_date','product','origination_year','original_balance','balance',
               'term_years','remaining_years','eir','origin_dsr','origin_util','credit_impaired',
               'lgd_base','recovery_fraction','recovery_year',*features]].copy()
scenarios = pd.DataFrame([
    (name, weight, t, round(7 + shift*np.exp(-.25*(t-1)),3), mult)
    for name,weight,shift,mult in [('Upside',.2,-1.4,.9),('Base',.55,.4,1),('Downside',.25,3.2,1.2)]
    for t in range(1,8)
], columns=['scenario','weight','year_ahead','unemployment_pct','lgd_multiplier'])
for name, frame in [('loan_year_history',panel),('reporting_portfolio',portfolio),
                    ('macro_history',history),('macro_scenarios',scenarios)]:
    frame.to_csv(root/f'{name}.csv',index=False)

assert not panel.duplicated(['loan_id','observation_date']).any()
assert panel.groupby('loan_id').default_next_year.sum().max() == 1
assert panel.loc[panel.default_next_year.eq(1)].set_index('loan_id').outcome_year.eq(
    panel.groupby('loan_id').outcome_year.max()).dropna().loc[lambda v:v.index.isin(
        panel.loc[panel.default_next_year.eq(1),'loan_id'])].all()
assert portfolio.loan_id.is_unique and not set(portfolio.loan_id)&set(panel.loan_id)
assert np.allclose(scenarios.groupby('year_ahead').weight.sum(),1)
train = panel.outcome_year.le(2022)
test = panel.outcome_year.ge(2024)
model = LogisticRegression(max_iter=1000).fit(panel.loc[train,features], panel.loc[train,'default_next_year'])
p = model.predict_proba(panel.loc[test,features])[:,1]
y = panel.loc[test,'default_next_year']
# Verify the ECL projection kernel on all performing loans for each scenario.
for scenario, rows in scenarios.groupby('scenario'):
    surv = np.ones(len(portfolio))
    ecl = np.zeros(len(portfolio))
    for row in rows.itertuples():
        t = row.year_ahead
        inputs = portfolio[features].copy()
        inputs['age_years'] += t-1
        inputs['unemployment_pct'] = row.unemployment_pct
        applies = (portfolio.remaining_years >= t) & portfolio.credit_impaired.eq(0)
        q = model.predict_proba(inputs)[:,1] * applies
        ead = portfolio.balance * (1-(t-1)/portfolio.remaining_years).clip(lower=0)
        ecl += surv*q*ead*(portfolio.lgd_base*row.lgd_multiplier).clip(upper=1)/(1+portfolio.eir)**t
        surv *= 1-q
    assert np.isfinite(ecl).all() and (ecl>=0).all()
    print(scenario, round(ecl.sum(),2))
print(len(panel), panel.loan_id.nunique(), int(panel.default_next_year.sum()),
      len(portfolio), int(portfolio.credit_impaired.sum()), len(y), y.mean(),
      p.mean(), roc_auc_score(y,p), brier_score_loss(y,p))
