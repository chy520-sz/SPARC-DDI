"""Role-preserving retrieval and endpoint label diffusion for two unseen drugs."""

import numpy as np
from rdkit import DataStructs
from scipy.sparse import csr_matrix

from audit_p83_label_transfer import mechanism_matrix
from nonparametric_ddi86 import GRAPH_K, WALK_DECAY, normalize, top_weights
from p1_group_metrics import N_CLASSES


class PairRetrieval:
    def __init__(self, train, query, fps, targets):
        self.known = sorted(set(train.ID1) | set(train.ID2))
        self.cold = sorted(set(query.ID1) | set(query.ID2))
        if set(self.known) & set(self.cold):
            raise ValueError('Double-cold endpoints overlap the training drugs')
        self.fps = fps
        self.targets = targets
        self.reference_fps = [fps[drug] for drug in self.known]
        self.pairs, inverse = self.encode_pairs(train, self.known)
        y = train.Y.to_numpy()
        self.events = csr_matrix((1 / np.bincount(inverse)[inverse], (inverse, y)),
                                 shape=(len(self.pairs), N_CLASSES), dtype=np.float32).T.tocsr()
        self.prior = np.bincount(y, minlength=N_CLASSES).astype(float) / len(y)
        self.queries, self.repeat = self.encode_pairs(query, self.cold)
        self.direct = {channel: self.similarity(self.cold, channel) for channel in ('morgan', 'target')}

    @staticmethod
    def encode_pairs(rows, drugs):
        ids = {drug: index for index, drug in enumerate(drugs)}
        endpoints = rows[['ID1', 'ID2']].apply(lambda col: col.map(ids)).to_numpy(dtype=np.int64)
        return np.unique(endpoints, axis=0, return_inverse=True)

    def similarity(self, drugs, channel):
        if channel == 'morgan':
            return np.asarray([DataStructs.BulkTanimotoSimilarity(self.fps[d], self.reference_fps) for d in drugs],
                              dtype=np.float32)
        return np.nan_to_num(mechanism_matrix(drugs, self.known, self.targets)[0]).astype(np.float32)

    def pair_scores(self, endpoints, similarity):
        head, tail = endpoints.T
        left, right = self.pairs.T
        scores = similarity[np.ix_(head, left)]
        scores *= similarity[np.ix_(tail, right)]
        np.sqrt(scores, out=scores)
        return scores

    def vote(self, similarity, grid=()):
        """Aggregate train events, sharing KNN boundary mass evenly among ties."""
        settings = tuple(grid) if grid else (None,)
        shape = (len(self.queries), N_CLASSES)
        probabilities = {k: np.broadcast_to(self.prior, shape).copy() for k in settings}
        usable = np.zeros(len(self.queries), dtype=bool)
        positions = [max(len(self.pairs) - k, 0) for k in grid]
        for start in range(0, len(self.queries), 64):
            block = slice(start, start + 64)
            scores = self.pair_scores(self.queries[block], similarity)
            active = scores.max(axis=1) > 0
            usable[block] = active
            if not active.any():
                continue
            if not grid:
                probabilities[None][block][active] = normalize((self.events @ scores.T).T)[active]
                continue
            cutoffs = np.partition(scores, positions, axis=1)[:, positions]
            for column, k in enumerate(grid):
                boundary = cutoffs[:, column, None]
                rows, refs = np.nonzero((scores >= boundary) & (scores > 0))
                affinity = scores[rows, refs]
                tied = affinity == boundary[rows, 0]
                above = np.bincount(rows[~tied], minlength=len(scores))
                counts = np.bincount(rows[tied], minlength=len(scores))
                fraction = np.minimum(1, (k - above) / np.maximum(counts, 1))
                affinity[tied] *= fraction[rows[tied]]
                selected = csr_matrix((affinity, (refs, rows)), shape=(len(self.pairs), len(scores)))
                events = (self.events @ selected).toarray().T
                probabilities[k][block][active] = normalize(events)[active]
        return {k: p[self.repeat] for k, p in probabilities.items()}, usable[self.repeat]

    def knn(self, grid):
        morgan, chemical = self.vote(self.direct['morgan'], grid)
        target, supported = self.vote(self.direct['target'], grid)
        return {k: {'morgan_knn': morgan[k], 'target_knn': target[k],
                    'target_then_morgan_knn': np.where(supported[:, None], target[k], morgan[k])}
                for k in grid}, (chemical, supported)

    def diffusion(self, steps):
        """Propagate both query endpoints through train-only drug graphs before voting."""
        scores = {}
        for channel, direct in self.direct.items():
            graph = self.similarity(self.known, channel)
            np.fill_diagonal(graph, 0)
            transition = csr_matrix(top_weights(graph, GRAPH_K).T)
            walk = top_weights(direct, GRAPH_K)
            total = walk.copy()
            for step in range(1, max(steps) + 1):
                walk = (transition @ walk.T).T
                total += WALK_DECAY ** step * walk
                if step in steps:
                    scores[channel, step] = self.vote(total)
        return {step: {
            'morgan_propagation': scores['morgan', step][0][None],
            'target_then_morgan_propagation': np.where(scores['target', step][1][:, None],
                                                       scores['target', step][0][None],
                                                       scores['morgan', step][0][None]),
        } for step in steps}
