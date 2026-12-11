"""Generate explicitly synthetic loan/churn fixtures; never real customer data."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent


def generate():
    rng = np.random.default_rng(42)
    n = 400
    loan = pd.DataFrame({
        "income": rng.uniform(20000, 120000, n).round(2),
        "debt_ratio": rng.uniform(0, 0.8, n).round(3),
        "credit_score": rng.integers(450, 851, n),
        "employment": rng.choice(["salaried", "self_employed", "contract"], n),
    })
    latent = ((loan.credit_score - 650) / 75 + (loan.income - 60000) / 50000
              - 3 * (loan.debt_ratio - 0.3) + 0.35 * (loan.employment == "salaried")
              + rng.normal(0, 0.7, n))
    loan["approved"] = (latent > 0).astype(int)
    churn = pd.DataFrame({
        "tenure_months": rng.integers(1, 73, n),
        "monthly_charge": rng.uniform(20, 130, n).round(2),
        "support_calls": rng.poisson(2, n),
        "contract": rng.choice(["monthly", "annual", "two_year"], n),
    })
    latent = (1.2 * (churn.contract == "monthly") + 0.4 * churn.support_calls
              + (churn.monthly_charge - 70) / 65 - churn.tenure_months / 60
              + rng.normal(0, 0.8, n))
    churn["churned"] = (latent > 1.2).astype(int)
    for name, frame, target in [("loan", loan, "approved"), ("churn", churn, "churned")]:
        # Missingness is introduced after labels are generated.
        for col in frame.columns.drop(target):
            frame.loc[rng.random(n) < 0.04, col] = np.nan
        train, test = train_test_split(frame, test_size=0.25, stratify=frame[target], random_state=42)
        train.to_csv(ROOT / f"{name}_train.csv", index=False)
        test.to_csv(ROOT / f"{name}_test.csv", index=False)
        print(name, "train/test rows:", len(train), len(test))


if __name__ == "__main__":
    generate()
