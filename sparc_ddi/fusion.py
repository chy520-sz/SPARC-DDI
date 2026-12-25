"""SDCR-Gate: mix model probabilities with directed chemical votes."""

import numpy as np
from scipy.special import expit


def fuse(base, votes, mask, weight):
    result = base.astype(np.float64, copy=True)
    result[mask] = (1 - weight) * base[mask] + weight * votes[mask]
    return result


def sigmoid_fuse(base, votes, active, smax, params):
    lo, hi, center, slope = params
    if not 0 <= lo <= hi <= 1 or slope <= 0:
        raise ValueError("Sigmoid gate must be bounded and monotone")
    weights = np.where(active, lo + (hi - lo) * expit(slope * (smax - center)), 0.0)
    return fuse(base, votes, active, weights[active, None]), weights
