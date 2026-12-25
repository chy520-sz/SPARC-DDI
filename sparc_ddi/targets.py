"""Train-only target vocabulary, IDF weights and low-rank target projection."""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from .config import WIDTH


def target_matrix(drugs, profiles, vocabulary):
    offsets = {feature: index for index, feature in enumerate(vocabulary)}
    rows, columns = [], []
    for i, drug in enumerate(drugs):
        known = sorted(profiles.get(drug, set()) & offsets.keys())
        rows.extend([i] * len(known))
        columns.extend(offsets[key] for key in known)
    return csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, columns)),
        shape=(len(drugs), len(vocabulary)),
        dtype=np.float32,
    )


def fit_target_transform(train_ids, train_profiles):
    if set(train_profiles) - set(train_ids):
        raise ValueError("Target fitting received a non-training drug")
    vocabulary = sorted(set().union(*train_profiles.values()))
    fit = target_matrix(train_ids, train_profiles, vocabulary)
    df = np.asarray(fit.sum(0)).ravel().astype(np.int64)
    if len(vocabulary) < WIDTH or (df == 0).any():
        raise ValueError("Insufficient outer-train target support")
    idf = (np.log((1 + len(train_ids)) / (1 + df)) + 1).astype(np.float32)
    projection = TruncatedSVD(n_components=WIDTH, n_iter=7, random_state=42)
    projection.fit(fit.multiply(idf).tocsr())
    return dict(
        vocabulary=vocabulary,
        df=df,
        idf=idf,
        components=projection.components_.astype(np.float32),
        explained_variance=float(projection.explained_variance_ratio_.sum()),
    )
