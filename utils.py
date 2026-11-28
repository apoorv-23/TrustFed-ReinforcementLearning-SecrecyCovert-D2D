import math
import os
import random
import numpy as np
import torch

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def dbm_to_watt(dbm):
    return 10.0 ** ((np.asarray(dbm, dtype=np.float64) - 30.0) / 10.0)

def db_to_lin(x_db):
    return 10.0 ** (np.asarray(x_db, dtype=np.float64) / 10.0)

def lin_to_db(x):
    return 10.0 * np.log10(np.maximum(np.asarray(x, dtype=np.float64), 1e-300))

def noise_power_dbm(cfg) -> float:
    # sigma^2 = N_0 + 10 log10(BW) + N_F (dBm).
    return cfg.noise_psd_dbm_hz + 10.0 * math.log10(cfg.rb_bandwidth_hz) + cfg.noise_figure_db

def jain_fairness(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    total = x.sum()
    return float(total ** 2 / (len(x) * np.sum(x ** 2))) if total > 0 else 0.0

def sample_points_in_circle(radius: float, n: int) -> np.ndarray:
    r = radius * np.sqrt(np.random.rand(n))
    theta = 2 * np.pi * np.random.rand(n)
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
