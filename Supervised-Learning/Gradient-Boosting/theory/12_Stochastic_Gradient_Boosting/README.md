# 12 · Stochastic boosting

With n training rows and fraction f, a stage fits on approximately fn rows sampled without replacement. For n=100 and f=0.6, the tree sees 60 distinct observations. The remaining 40 provide an out-of-bag diagnostic for that round. The new tree still updates every row’s running prediction before the next round.

For a fixed model and a uniformly sampled subset S of size k, each row appears with probability k/n. Therefore the expected sample mean of the gradients equals the population mean. Tree construction is nonlinear, so the expected sampled **tree** need not equal the full-data tree.

Randomization can decorrelate corrections, reduce runtime and improve generalization. At very low fractions the next tree may have too few examples of a rare class. Small leaves make these fluctuations worse. Try a lower rate or larger leaves and allow more rounds.

![Subsampling compared at two learning rates](../../outputs/visualizations/regularization.png)

The lower panels of [classic.py](../../sklearn/classic.py) compare fractions 0.4, 0.6, 0.8 and 1.0. The full-data case has no excluded rows. Feature sampling randomizes candidate columns independently of the row fraction. Fit times vary with the machine and workload.

## Practice

Repeat the experiment over five seeds. Compare average validation error and its spread before choosing a sampling fraction. Explain why repeated reuse of rows prevents treating OOB scores as a final test.

[Module guide](../../README.md) · [Next lesson](../13_Hyperparameter_Tuning/README.md)
