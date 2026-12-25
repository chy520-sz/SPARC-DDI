"""A: same-partner chemical retrieval with direction-specific event votes."""

import numpy as np
import pandas as pd
from rdkit import DataStructs

from .config import CLASSES, K
from .data import drug_ids


def partner_index(train, training):
    """Use a drug once per direction, with its observed training event distribution."""
    lookup = {drug: index for index, drug in enumerate(training)}
    index = {}
    for first, second, role in (("ID1", "ID2", "head"), ("ID2", "ID1", "tail")):
        for partner, pairs in train.groupby(second, sort=False):
            candidates = sorted(pairs[first].unique())
            code = pd.Categorical(pairs[first], categories=candidates).codes.astype(np.int64)
            events = pairs.Y.to_numpy()
            counts = np.bincount(code * CLASSES + events, minlength=len(candidates) * CLASSES)
            counts = counts.reshape(len(candidates), CLASSES)
            index[partner, role] = (
                np.array([lookup[drug] for drug in candidates]),
                counts / counts.sum(axis=1, keepdims=True),
            )
    return index


def top_weights(scores):
    """Vectorized P8.3 weights with shared mass for ties at the Kth neighbor."""
    k = min(K, scores.shape[1])
    boundary = np.partition(scores, scores.shape[1] - k, axis=1)[:, -k, None]
    above = scores > boundary
    tied = (scores == boundary) & (scores > 0)
    top = np.minimum((scores > 0).sum(1), K)
    tie_count = tied.sum(axis=1)
    fraction = (top - above.sum(1)) / np.maximum(tie_count, 1)
    weights = scores * (above + tied * fraction[:, None])
    return np.divide(
        weights,
        weights.sum(axis=1, keepdims=True),
        out=np.zeros_like(weights),
        where=weights.sum(axis=1, keepdims=True) > 0,
    )


def directed_votes(train, query, fingerprints):
    known = sorted(drug_ids(train))
    h = query.ID1.isin(known).to_numpy()
    t = query.ID2.isin(known).to_numpy()
    if not np.all(h ^ t) or not train.index.intersection(query.index).empty:
        raise ValueError("Same-partner retrieval requires disjoint single-cold queries")
    frame = pd.DataFrame(
        dict(
            drug=np.where(h, query.ID2, query.ID1),
            partner=np.where(h, query.ID1, query.ID2),
            cold_role=np.where(h, "tail", "head"),
        )
    )
    cold = sorted(frame.drug.unique())
    bank = [fingerprints[d] for d in known]
    similarity = np.asarray(
        [DataStructs.BulkTanimotoSimilarity(fingerprints[d], bank) for d in cold]
    )
    rows = frame.drug.map({d: i for i, d in enumerate(cold)}).to_numpy()
    index = partner_index(train, known)
    result = np.zeros((len(query), CLASSES), dtype=np.float64)
    maximum = np.zeros(len(query), dtype=np.float64)
    for key, offsets in frame.groupby(["partner", "cold_role"], sort=False).indices.items():
        if key not in index:
            continue
        references, probabilities = index[key]
        relevant = similarity[np.ix_(rows[offsets], references)]
        maximum[offsets] = relevant.max(1)
        result[offsets] = top_weights(relevant) @ probabilities
    mask = maximum > 0
    if np.any((maximum < 0) | (maximum > 1)):
        raise ValueError("Invalid Tanimoto similarity")
    np.testing.assert_allclose(result.sum(1), mask, atol=1e-12, rtol=0)
    return result, mask, maximum
