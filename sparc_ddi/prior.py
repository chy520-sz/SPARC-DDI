"""C: role-conditioned counts and smoothed event calibration."""

import numpy as np
from scipy.special import softmax

from .config import CLASSES
from .data import drug_ids


def known_partner_counts(train, query):
    """Select the only seen endpoint, then look up its observed role counts."""
    known = drug_ids(train)
    h_seen, t_seen = query.ID1.isin(known).to_numpy(), query.ID2.isin(known).to_numpy()
    if not np.all(h_seen ^ t_seen) or not query.index.intersection(train.index).empty:
        raise ValueError("C13 requires an unseen endpoint and disjoint score rows")
    counts = np.zeros((len(query), CLASSES), dtype=np.int64)
    for mask, role in ((h_seen, "ID1"), (t_seen, "ID2")):
        by_drug = (
            train.groupby([role, "Y"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=np.arange(CLASSES), fill_value=0)
        )
        counts[mask] = by_drug.reindex(query.loc[mask, role], fill_value=0).to_numpy()
    return counts


def shift(counts, alpha, epsilon, beta):
    # q sums to one per partner/role. An unobserved role has uniform q and no mask bonus.
    smoothed = counts + epsilon
    z = alpha * np.log(smoothed / smoothed.sum(1, keepdims=True)) + beta * (counts > 0)
    z[counts.sum(1) == 0] = 0.0
    return z


def role_probability(base, counts, params):
    update = shift(counts, *params)
    active = np.ptp(update, axis=1) > 0
    calibrated = base.astype(np.float64, copy=True)
    calibrated[active] = softmax(
        np.log(np.maximum(calibrated[active], np.finfo(float).tiny)) + update[active], axis=1
    )
    return calibrated
