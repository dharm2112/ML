from loan import report, train

if __name__ == "__main__":
    metrics = train()
    report("loans.json", metrics)
    print(metrics["best"], metrics["roc_auc"])
