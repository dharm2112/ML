"""Generate five additional synthetic educational projects, never real records."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent


def generate():
    rng = np.random.default_rng(42)
    n = 400
    credit = pd.DataFrame({"income": rng.uniform(20000, 120000, n), "debt_ratio": rng.uniform(0, 0.9, n),
                           "late_payments": rng.poisson(1, n), "employment": rng.choice(["salaried", "contract"], n)})
    credit["defaulted"] = ((3 * credit.debt_ratio + 0.6 * credit.late_payments - credit.income / 80000 + rng.normal(0, 0.6, n)) > 1.5).astype(int)
    fraud = pd.DataFrame({"amount": rng.lognormal(4, 1.2, n), "transactions_day": rng.poisson(3, n),
                          "distance_km": rng.exponential(100, n), "channel": rng.choice(["online", "store"], n)})
    risk = np.log1p(fraud.amount) + 0.4 * fraud.transactions_day + fraud.distance_km / 100 + rng.normal(0, 0.5, n)
    fraud["fraudulent"] = (risk > 9.5).astype(int)
    student = pd.DataFrame({"study_hours": rng.uniform(0, 10, n), "attendance": rng.uniform(40, 100, n),
                            "prior_score": rng.uniform(20, 90, n), "study_mode": rng.choice(["solo", "group"], n)})
    student["score"] = np.clip(8 + 3 * student.study_hours + 0.25 * student.attendance + 0.35 * student.prior_score + rng.normal(0, 5, n), 0, 100)
    sales = pd.DataFrame({"advertising": rng.uniform(0, 1000, n), "price": rng.uniform(5, 50, n),
                          "footfall": rng.integers(20, 400, n), "promotion": rng.choice(["yes", "no"], n)})
    sales["units"] = np.maximum(0, 0.4 * sales.footfall + 0.08 * sales.advertising - 2 * sales.price + 30 * (sales.promotion == "yes") + rng.normal(0, 12, n))
    crop = pd.DataFrame({"rainfall_mm": rng.uniform(200, 1400, n), "temperature_c": rng.uniform(10, 40, n),
                         "fertilizer": rng.uniform(0, 200, n), "soil": rng.choice(["loam", "clay", "sand"], n)})
    crop["yield_tonnes_ha"] = np.maximum(0, 2 + 0.004 * crop.rainfall_mm + 0.01 * crop.fertilizer - 0.015 * (crop.temperature_c - 25) ** 2 + 0.7 * (crop.soil == "loam") + rng.normal(0, 0.4, n))
    for name, frame, target, classification in [("credit", credit, "defaulted", True), ("fraud", fraud, "fraudulent", True),
            ("student", student, "score", False), ("sales", sales, "units", False), ("crop", crop, "yield_tonnes_ha", False)]:
        for col in frame.columns.drop(target):
            frame.loc[rng.random(n) < 0.03, col] = np.nan
        train, test = train_test_split(frame, test_size=0.25, stratify=frame[target] if classification else None, random_state=42)
        train.to_csv(ROOT / f"{name}_train.csv", index=False)
        test.to_csv(ROOT / f"{name}_test.csv", index=False)
        print(name, "train/test:", len(train), len(test))


if __name__ == "__main__":
    generate()
