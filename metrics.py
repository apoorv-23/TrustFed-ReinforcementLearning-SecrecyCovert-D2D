import numpy as np
import pandas as pd
from scipy import stats


def mean_ci(x, level: float = 0.95):
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = x.mean()
    sd = x.std(ddof=1) if n > 1 else 0.0
    half = stats.t.ppf(0.5 + level / 2, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return float(m), float(sd), float(half)
