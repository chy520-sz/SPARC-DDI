"""Build directed neighbor votes and fit a relation mixture on cold-drug folds."""
import numpy as np
import pandas as pd
from rdkit import DataStructs
from scipy.optimize import minimize

from audit_cross_model_chemical import drug_ids
from audit_p83_label_transfer import K, mechanism_matrix, partner_index
from p1_group_metrics import N_CLASSES


CHANNELS = ('chemical', 'target', 'enzyme', 'transporter', 'random_enzyme', 'random_transporter')
LEARNED = {'target_only': (0, 1), 'true_relations': (0, 1, 2, 3), 'random_relations': (0, 1, 4, 5)}
FOLDS = 5
L2 = .003
EPSILON = .01


def top_weights(scores):
    """Vectorized P8.3 weights with shared mass for ties at the Kth neighbor."""
    k = min(K, scores.shape[1])
    boundary = np.partition(scores, scores.shape[1]-k, axis=1)[:, -k, None]
    above = scores > boundary
    tied = (scores == boundary) & (scores > 0)
    top = np.minimum((scores > 0).sum(1), K)
    tie_count = tied.sum(axis=1)
    fraction = (top - above.sum(1)) / np.maximum(tie_count, 1)
    weights = scores * (above + tied * fraction[:, None])
    return np.divide(weights, weights.sum(axis=1, keepdims=True), out=np.zeros_like(weights),
                     where=weights.sum(axis=1, keepdims=True) > 0)


def degree_average(weights, labels, strata):
    """Use exact same-partner degree strata and record how much vote mass can move."""
    expected = np.zeros((weights.shape[0], labels.shape[1]), dtype=np.float64)
    movable = np.zeros(weights.shape[0], dtype=np.float64)
    for degree in np.unique(strata):
        pool = strata == degree
        part = weights[:, pool]
        if not part.any():
            continue
        mass = part.sum(1)
        expected += mass[:, None] * labels[pool].mean(axis=0)
        movable += np.where((part == 0).any(axis=1), mass, 0)
    return expected, movable


def neighbor_votes(frame, train, fingerprints, profiles, *, labels=None):
    reference = sorted(drug_ids(train))
    cold = sorted(frame.drug.unique())
    if set(cold) & set(reference):
        raise ValueError('Neighbor fold contains a query drug')
    lookup = {drug: i for i, drug in enumerate(cold)}
    chem_refs = [fingerprints[drug] for drug in reference]
    chemical = np.asarray([DataStructs.BulkTanimotoSimilarity(fingerprints[drug], chem_refs) for drug in cold])
    mechanisms = [mechanism_matrix(cold, reference, profiles[channel])
                  for channel in ('target', 'enzyme', 'transporter')]
    similarities = [chemical, *(np.nan_to_num(entry[0]) for entry in mechanisms)]
    # Shared joint degrees make the random control preserve both newly added annotation counts.
    enzyme_degree, transporter_degree = (entry[2] for entry in mechanisms[1:])
    joint_degree = enzyme_degree * (1 + transporter_degree.max()) + transporter_degree
    index = partner_index(train, reference)
    shape = (len(frame), len(CHANNELS))
    votes = np.zeros(shape if labels is not None else (*shape, N_CLASSES), dtype=np.float64)
    active = np.zeros(shape, dtype=bool)
    movable = np.zeros((len(frame), 2), dtype=np.float64)
    prior = np.bincount(train.Y, minlength=N_CLASSES).astype(np.float64)
    prior /= prior.sum()
    fallback = None if labels is not None else np.broadcast_to(prior, (len(frame), N_CLASSES)).copy()

    for key, offsets in frame.groupby(['partner', 'cold_role'], sort=False).indices.items():
        if key not in index:
            continue
        candidates, distributions = index[key]
        q = np.asarray([lookup[drug] for drug in frame.drug.iloc[offsets]])
        ix = np.ix_(q, candidates)
        def take(out):
            if labels is None:
                return out
            return out[np.arange(len(offsets)), labels[offsets]]

        if fallback is not None:
            fallback[offsets] = distributions.mean(axis=0)
        for channel, similarity in enumerate(similarities):
            weights = top_weights(similarity[ix])
            active[offsets, channel] = weights.any(axis=1)
            votes[offsets, channel] = take(weights @ distributions)
            if channel >= 2:
                expected, mass = degree_average(weights, distributions, joint_degree[candidates])
                active[offsets, channel+2] = active[offsets, channel]
                votes[offsets, channel+2] = take(expected)
                movable[offsets, channel-2] = mass
    np.testing.assert_array_equal(active[:, 2:4], active[:, 4:6])
    if labels is None:
        np.testing.assert_allclose(votes.sum(axis=2), active, atol=1e-12, rtol=0)
    return votes, active, movable, fallback


def oof_votes(train, fingerprints, profiles, seed):
    drugs = sorted(drug_ids(train))
    folds = np.array_split(np.random.default_rng(seed).permutation(drugs), FOLDS)
    outputs, partitions = [], []
    for number, held in enumerate(folds):
        in_head, in_tail = train.ID1.isin(held), train.ID2.isin(held)
        reference = train.loc[~in_head & ~in_tail]
        known = drug_ids(reference)
        query = train.loc[(in_head & train.ID2.isin(known)) | (in_tail & train.ID1.isin(known))]
        cold_head = query.ID1.isin(held)
        frame = pd.DataFrame(dict(drug=np.where(cold_head, query.ID1, query.ID2),
                                  partner=np.where(cold_head, query.ID2, query.ID1),
                                  cold_role=np.where(cold_head, 'head', 'tail')))
        if set(frame.drug) & known or not set(frame.drug) <= set(held):
            raise ValueError('Fold fails cold-drug isolation')
        labels = query.Y.to_numpy()
        votes, active, movable, _ = neighbor_votes(frame, reference, fingerprints, profiles, labels=labels)
        outputs.append((votes, active, labels, frame.drug.to_numpy(dtype=str), frame.cold_role.to_numpy(dtype=str),
                        query.index.to_numpy(), np.full(len(frame), number, dtype=np.int8)))
        partitions.append(dict(fold=number, held_drugs=sorted(held.tolist()), training_rows=len(reference),
                               query_rows=len(frame), observed_query_drugs=int(frame.drug.nunique()),
                               active_by_channel=dict(zip(CHANNELS, active.sum(axis=0).tolist())),
                               mean_random_movable_mass=movable.mean(axis=0).tolist()))
        print(f'OOF fold {number}: {len(reference):,} reference rows, {len(frame):,} query rows', flush=True)
    fields = ('true_votes', 'active', 'y', 'drug', 'cold_role', 'row', 'fold')
    return dict(zip(fields, map(np.concatenate, zip(*outputs)))), partitions


def fit_mixture(oof):
    """Optimize a class-balanced log loss of votes among the present channels."""
    y = oof['y']
    event_mass = np.bincount(y, minlength=N_CLASSES)
    records = {}
    for arm, columns in LEARNED.items():
        active = oof['active'][:, columns]
        available = active.any(1)
        active = active[available]
        votes = oof['true_votes'][available][:, columns]
        mass = 1 / np.sqrt(event_mass[y[available]])
        mass /= mass.sum()

        def objective(log_weight):
            weighted = np.exp(log_weight) * active
            weights = weighted / weighted.sum(axis=1, keepdims=True)
            mean = (weights * votes).sum(axis=1)
            probabilities = (1-EPSILON)*mean + EPSILON/N_CLASSES
            loss = -mass @ np.log(probabilities) + .5 * L2 * (log_weight @ log_weight)
            jac = -((1-EPSILON)*mass/probabilities) @ (weights*(votes-mean[:, None])) + L2*log_weight
            return loss, jac

        initial = np.zeros(len(columns))
        result = minimize(objective, initial, jac=True, method='L-BFGS-B',
                          bounds=[(-5, 5)] * len(columns), options=dict(ftol=1e-11, maxiter=100))
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f'{arm} mixture fitting failed: {result.message}')
        weight = np.exp(result.x)
        weight /= weight.sum()
        records[arm] = dict(weights=dict(zip((CHANNELS[i] for i in columns), weight.tolist())),
                            rows=int(available.sum()), initial_loss=float(objective(initial)[0]),
                            fitted_loss=float(result.fun), iterations=int(result.nit))
    return records
