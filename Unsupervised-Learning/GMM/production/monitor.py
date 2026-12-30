import joblib
import numpy as np
from segments import MODEL, customers, inspect_batch, save

if __name__ == "__main__":
    pipe = joblib.load(MODEL)
    frame = customers()
    reference = inspect_batch(pipe, frame)
    frame.iloc[::3, 0] += 180
    changed = inspect_batch(pipe, frame)
    shift = np.subtract(changed["mean_memberships"], reference["mean_memberships"])
    save("drift.json", dict(reference=reference, simulated=changed,
                            membership_delta=shift.tolist(),
                            log_density_delta=changed["mean_log_density"] - reference["mean_log_density"]))
