# 7 · Learner Weight Alpha

**Goal** — Derive the signed vote.

Adding a vote α multiplies correct losses by exp(−α) and incorrect losses by exp(α). Their total relative loss is Z(α) = (1−ε)exp(−α) + ε exp(α).

Differentiate and set the slope to zero. This gives ε exp(α) = (1−ε)exp(−α). Divide by ε and multiply by exp(α) to get exp(2α) = (1−ε)/ε. Taking natural logs gives

$$\alpha = \tfrac12 \ln\frac{1-\epsilon}{\epsilon}.$$

The second derivative equals Z and stays positive. Errors 0.2, 0.5 and 0.8 give votes +0.693, 0 and −0.693. A learning rate below one shrinks this exact step.

## Practice

Calculate the vote for 0.125. Compare it with the second printed vote.

[Module guide](../../README.md) · [Previous lesson](../06_Weighted_Error/README.md) · [Next lesson](../08_Sample_Weight_Update/README.md)
