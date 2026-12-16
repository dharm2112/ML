def engineer(frame):
    # An account in its first month has zero completed months.
    return frame.assign(calls_per_month=frame.support_calls / (1 + frame.tenure_months))
