"""Reproducibly generate the synthetic Bank Loan Approval teaching dataset.

Run: python data/make_dataset.py

Writes data/loan_applications.csv (labelled) and data/new_applications.csv
(unlabelled intake rows for the demo batch). All PII strings are fabricated.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED = 42


def make_applications(n: int = 900, seed: int = SEED) -> pd.DataFrame:
    """Create intake features, post-decision leakage columns and a policy label."""
    rng = np.random.default_rng(seed)

    # Protected attributes (kept for fairness auditing ONLY, never used as features).
    gender = rng.choice(["F", "M", "Other"], size=n, p=[0.48, 0.48, 0.04])
    marital_status = rng.choice(["single", "married", "divorced"], size=n, p=[0.42, 0.50, 0.08])
    religion = rng.choice(["A", "B", "C"], size=n, p=[0.55, 0.30, 0.15])
    age = rng.integers(21, 66, size=n)

    # Checkout-/intake-safe numeric features.
    monthly_income = np.clip(rng.lognormal(np.log(90000), 0.55, size=n), 20000, 600000)
    credit_score = np.clip(rng.normal(660, 85, size=n), 300, 850)
    loan_amount = np.clip(rng.lognormal(np.log(650000), 0.75, size=n), 50000, 5_000_000)
    loan_term_months = rng.choice([12, 24, 36, 48, 60], size=n)
    existing_monthly_debt = monthly_income * rng.uniform(0.0, 0.35, size=n)
    savings_balance = np.clip(rng.lognormal(np.log(120000), 1.0, size=n), 0, 3_000_000)
    employment_years = np.clip(rng.gamma(2.5, 4.0, size=n), 0, 35)

    employment_type = rng.choice(
        ["salaried", "self_employed", "business", "unemployed"],
        size=n, p=[0.54, 0.22, 0.19, 0.05],
    )
    loan_purpose = rng.choice(
        ["home", "auto", "education", "business", "personal"],
        size=n, p=[0.27, 0.20, 0.15, 0.20, 0.18],
    )
    city_tier = rng.choice(["metro", "tier2", "rural"], size=n, p=[0.45, 0.35, 0.20])
    education_level = rng.choice(
        ["high_school", "bachelor", "master"], size=n, p=[0.35, 0.45, 0.20]
    )

    # Intake-safe derived affordability ratios.
    debt_to_income = existing_monthly_debt / monthly_income
    loan_to_annual_income = loan_amount / (12.0 * monthly_income)
    monthly_installment_est = loan_amount / loan_term_months

    # Policy label: creditworthiness signal with mild nonlinearity and noise.
    # Deliberately independent of protected attributes, though income/credit
    # distributions vary slightly by city tier (realistic proxy-bias risk).
    emp_bonus = pd.Series(employment_type).map(
        {"salaried": 0.55, "business": 0.25, "self_employed": 0.10, "unemployed": -1.10}
    ).to_numpy()
    purpose_bonus = pd.Series(loan_purpose).map(
        {"education": 0.35, "home": 0.20, "auto": 0.10, "personal": -0.10, "business": -0.25}
    ).to_numpy()
    logit = (
        -0.35
        + 2.6 * (credit_score - 660) / 100.0
        - 2.4 * debt_to_income
        - 1.3 * loan_to_annual_income
        + 0.45 * np.log1p(savings_balance / 100_000.0)
        + 0.50 * np.log1p(employment_years)
        + 0.20 * np.log1p(monthly_income / 100_000.0)
        + emp_bonus
        + purpose_bonus
        + rng.normal(0, 0.55, size=n)
    )
    prob_approve = 1.0 / (1.0 + np.exp(-logit))
    loan_approved = (prob_approve >= 0.58).astype(int)

    # Post-decision / future-leakage columns (rejected explicitly in pipeline.py).
    disbursed_amount = np.where(loan_approved == 1, loan_amount * rng.uniform(0.85, 1.0, size=n), np.nan)
    months_to_first_default = np.where(
        loan_approved == 1,
        rng.integers(1, 37, size=n),
        np.nan,
    )
    repaid_on_time = np.where(
        loan_approved == 1,
        (rng.random(size=n) < (0.72 + 0.20 * (credit_score - 660) / 300.0)).astype(float),
        np.nan,
    )

    df = pd.DataFrame({
        "application_id": np.arange(1, n + 1),
        "applicant_name": [f"Applicant {i:04d}" for i in range(1, n + 1)],
        "phone": [f"+92-3{i % 10:01d}-{1000000 + i * 37:07d}" for i in range(1, n + 1)],
        "cnic": [f"{10000 + i:05d}-{1234567 + i:07d}-{(i % 9) + 1}" for i in range(1, n + 1)],
        "gender": gender,
        "marital_status": marital_status,
        "religion": religion,
        "age": age,
        "monthly_income": monthly_income.round(0),
        "credit_score": credit_score.round(0),
        "loan_amount": loan_amount.round(0),
        "loan_term_months": loan_term_months,
        "existing_monthly_debt": existing_monthly_debt.round(0),
        "savings_balance": savings_balance.round(0),
        "employment_years": employment_years.round(1),
        "employment_type": employment_type,
        "loan_purpose": loan_purpose,
        "city_tier": city_tier,
        "education_level": education_level,
        "disbursed_amount": disbursed_amount.round(0),
        "months_to_first_default": months_to_first_default,
        "repaid_on_time": repaid_on_time,
        "loan_approved": loan_approved,
    })

    # Inject realistic intake missingness AFTER label generation.
    for col, rate in [
        ("monthly_income", 0.04),
        ("credit_score", 0.04),
        ("savings_balance", 0.06),
        ("employment_years", 0.05),
        ("employment_type", 0.03),
    ]:
        mask = rng.random(size=n) < rate
        df.loc[mask, col] = np.nan

    return df


def main() -> None:
    df = make_applications(n=900, seed=SEED)
    df.to_csv(ROOT / "loan_applications.csv", index=False)

    # Eight fresh intake rows (no outcome / no PII / no leakage columns) for demo batch.
    fresh = make_applications(n=8, seed=SEED + 1)
    intake_cols = [
        "monthly_income", "credit_score", "loan_amount", "loan_term_months",
        "existing_monthly_debt", "savings_balance", "employment_years",
        "employment_type", "loan_purpose", "city_tier", "education_level",
    ]
    fresh[intake_cols].to_csv(ROOT / "new_applications.csv", index=False)
    print(f"Wrote {len(df)} labelled rows (approval rate {df['loan_approved'].mean():.1%})")
    print(f"Missing values in intake features: {int(df[intake_cols].isna().sum().sum())}")
    print(f"Wrote {len(fresh)} unlabelled demo rows")


if __name__ == "__main__":
    main()
