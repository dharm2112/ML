from churn import Predictor

if __name__ == "__main__":
    print(Predictor().predict([dict(tenure_months=8, monthly_charge=77,
                                    support_calls=4, contract="monthly")]))
