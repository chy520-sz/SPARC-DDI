"""Train-only retrieval and graph diffusion for directed single-cold DDI86."""

import numpy as np
from rdkit import DataStructs
from scipy.sparse import csr_matrix

from audit_p83_label_transfer import K, mechanism_matrix, partner_index
from p10_neighbor_votes import top_weights as p10_top_weights
from p1_group_metrics import N_CLASSES


K_GRID = (1, 3, 5, 10, 20)
GRAPH_K = 20
WALK_LENGTHS = (2, 4)
WALK_DECAY = .5


def top_weights(scores, k):
    """Normalize positive top-k weights with fractional inclusion at ties."""
    if k == K:
        return p10_top_weights(scores)
    k = min(k, scores.shape[1])
    cutoff = np.partition(scores, scores.shape[1] - k, axis=1)[:, -k, None]
    above = scores > cutoff
    tied = (scores == cutoff) & (scores > 0)
    remaining = k - above.sum(axis=1)
    fraction = np.minimum(1, remaining / np.maximum(tied.sum(axis=1), 1))
    weights = scores * (above + tied * fraction[:, None])
    return normalize(weights)


def normalize(values):
    mass = values.sum(axis=1, keepdims=True)
    return np.divide(values, mass, out=np.zeros_like(values), where=mass > 0)


class Retrieval:
    def __init__(self, train, frame, fps, targets):
        self.known = sorted(set(train.ID1) | set(train.ID2))
        self.cold = sorted(frame.drug.unique())
        if set(self.known) & set(self.cold):
            raise ValueError('Query drugs overlap the training bank')
        self.fps = fps
        self.targets = targets
        self.reference_fps = [fps[d] for d in self.known]
        self.similarities = {channel: self.similarity(self.cold, channel) for channel in ('morgan', 'target')}
        cold_rows = frame.drug.map({drug: i for i, drug in enumerate(self.cold)}).to_numpy()
        bank = partner_index(train, self.known)
        prior = np.bincount(train.Y, minlength=N_CLASSES).astype(float) / len(train)
        self.prior = np.broadcast_to(prior, (len(frame), N_CLASSES)).copy()
        self.groups = []
        for key, offsets in frame.groupby(['partner', 'cold_role'], sort=False).indices.items():
            if key in bank:
                refs, labels = bank[key]
                self.groups.append((offsets, np.ix_(cold_rows[offsets], refs), labels))
                self.prior[offsets] = labels.mean(axis=0)

    def similarity(self, queries, channel):
        if channel == 'morgan':
            return np.asarray([DataStructs.BulkTanimotoSimilarity(self.fps[d], self.reference_fps)
                               for d in queries])
        return np.nan_to_num(mechanism_matrix(queries, self.known, self.targets)[0])

    def vote(self, similarity, k=None):
        probabilities = self.prior.copy()
        active = np.zeros(len(probabilities), dtype=bool)
        for offsets, indices, labels in self.groups:
            scores = similarity[indices]
            weights = normalize(scores) if k is None else top_weights(scores, k)
            present = weights.any(axis=1)
            probabilities[offsets[present]] = weights[present] @ labels
            active[offsets] = present
        return probabilities, active

    def knn(self, k):
        morgan, chemical = self.vote(self.similarities['morgan'], k)
        target, supported = self.vote(self.similarities['target'], k)
        return {'morgan_knn': morgan, 'target_knn': target,
                'target_then_morgan_knn': np.where(supported[:, None], target, morgan)}, (chemical, supported)

    def diffusion(self, steps, *, with_support=False):
        """Vote along walks through training drugs, with only training DDI labels as seeds."""
        diffused = {}
        for channel, direct in self.similarities.items():
            graph = self.similarity(self.known, channel)
            np.fill_diagonal(graph, 0)
            incoming = csr_matrix(top_weights(graph, GRAPH_K).T)
            walk = top_weights(direct, GRAPH_K)
            accumulated = walk.copy()
            for hop in range(1, max(steps) + 1):
                walk = (incoming @ walk.T).T
                accumulated += WALK_DECAY ** hop * walk
                if hop in steps:
                    diffused[channel, hop] = self.vote(accumulated)
        predictions, support = {}, {}
        for hop in steps:
            chemical, has_chemical = diffused['morgan', hop]
            target, has_target = diffused['target', hop]
            predictions[hop] = {
                'morgan_propagation': chemical,
                'target_then_morgan_propagation': np.where(has_target[:, None], target, chemical),
            }
            support[hop] = dict(morgan_propagation=has_chemical,
                                target_then_morgan_propagation=has_target | has_chemical)
        return (predictions, support) if with_support else predictions
