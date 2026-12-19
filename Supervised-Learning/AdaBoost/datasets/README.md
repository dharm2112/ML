# Offline datasets

| Data | Source and split | Target |
|---|---|---|
| [Simulated loans](loans.csv) | [Generator](generate.py), 600 rows with a stratified 450/150 split | approved, a random draw based on debt share and history |
| Digits | scikit-learn load_digits, 1,797 grayscale 8×8 images split 1,347/450 | Digit 0–9 |
| Housing | [Gradient Boosting fixtures](../../Gradient-Boosting/datasets/README.md), [80 train](housing_train.csv) and [20 test](housing_test.csv) | Price in lakhs |

Income and debt are monthly amounts in arbitrary units. History is measured in years. Run `python datasets/generate.py` from AdaBoost to recreate the synthetic CSV with seed 42. The housing prices and loan labels are for teaching only.
