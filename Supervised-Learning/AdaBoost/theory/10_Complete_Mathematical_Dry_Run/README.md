# 10 · Complete Mathematical Dry Run

**Goal** — Reproduce three rounds by hand.

Run `python from-scratch/boost.py` from the AdaBoost folder. Start with [0.2,0.2,0.2,0.2,0.2]. In the table, + means +1 and − means −1.

| Round | Predict + when | Missed rows | ε | α | Weights after normalization |
|---|---|---|---|---|---|
| 1 | x > 2.5 | 4 | 1/5 | 0.6931 | [1,1,1,4,1]/8 |
| 2 | x > 4.5 | 3 | 1/8 | 0.9730 | [1,1,7,4,1]/14 |
| 3 | x ≤ 3.5 | 1,2,5 | 3/14 | 0.6496 | [11,11,21,12,11]/66 |

The third rule gives up three light rows to correct the two heaviest. For x = 3, the vote becomes 0.6931 − 0.9730 + 0.6496 = 0.3697 using rounded terms. Full precision gives scores [−1.0165,−1.0165,0.3698,−0.9294,1.0165]. Their signs recover [−,−,+,−,+].

## Practice

Calculate the fourth score from the three rules. Why does the third stump help despite missing most rows?

[Module guide](../../README.md) · [Previous lesson](../09_Exponential_Loss/README.md) · [Next lesson](../11_Decision_Stump_Selection/README.md)
