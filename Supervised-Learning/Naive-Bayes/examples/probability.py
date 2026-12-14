"""Two ways to revise prior beliefs with evidence."""
from math import log


def posterior(priors, likelihoods):
    joint = [p * q for p, q in zip(priors, likelihoods, strict=True)]
    evidence = sum(joint)
    if evidence <= 0:
        raise ValueError("Observation has zero probability under every class")
    return [v / evidence for v in joint]


if __name__ == "__main__":
    print("Spam, ham given free", posterior([.2, .8], [.6, .05]))
    # Play cricket or stay home? Six play days and four rest days.
    # Sunny on 4/6 vs 1/4 days, calm on 5/6 vs 2/4. Add one per outcome.
    print("Sunny and calm", posterior([.6, .4], [5/8 * 6/8, 2/6 * 3/6]))
    print("Three classes", posterior([.5, .3, .2], [.2, .5, .25]))
    print("Duplicating free", posterior([.2, .8], [.6**2, .05**2]))
    for alpha in (0, .1, .5, 1, 10):
        print("Unseen term", alpha, alpha / (10 + 4 * alpha))
    print("Product and log score", .01**500, 500 * log(.01))
