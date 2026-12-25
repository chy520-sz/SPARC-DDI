"""P1.4.3 conditional associations for the two combination novelty measures."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


OUTCOMES = ('correct', 'true_probability')


def sum_by_stratum_and_drug(strata, drugs, values, shape):
    """Return the weighted totals in each event stratum and held-out drug."""
    return csr_matrix((values, (strata, drugs)), shape=shape)


class ClusterMoments:
    """Weighted regression after removing stratum intercepts in each draw."""

    def __init__(self, frame, exposure, strata_columns, pair_weight, adjusters=(), exposure_step=None):
        drugs, drug_names = pd.factorize(frame.drug, sort=True)
        strata = frame.groupby(strata_columns).ngroup().to_numpy()
        self.drug_count = len(drug_names)
        self.stratum_count = int(strata.max() + 1)
        row_counts = np.bincount(drugs)
        weights = np.ones(len(frame)) if pair_weight else 1 / row_counts[drugs]
        drug_rows = frame.drop_duplicates('drug').set_index('drug').loc[drug_names]
        fields = [exposure, 'heavy_atoms', 'fragment_types', *adjusters]
        if not np.array_equal(frame[fields].to_numpy(), drug_rows[fields].to_numpy()[drugs]):
            raise ValueError('Novelty and size covariates must be constant within each drug')
        fragment_counts = pd.get_dummies(drug_rows.fragment_types, drop_first=True, dtype=float)
        step = exposure_step if exposure_step is not None else (0.10 if exposure == 'novelty' else 1)
        self.x = np.column_stack((drug_rows[exposure] / step, drug_rows.heavy_atoms / 10,
                                  fragment_counts, drug_rows[list(adjusters)]))
        self.y = frame[list(OUTCOMES)].to_numpy(dtype=float)
        shape = (self.stratum_count, self.drug_count)
        self.counts = sum_by_stratum_and_drug(strata, drugs, weights, shape)
        self.outcome_sums = [sum_by_stratum_and_drug(strata, drugs, weights * y, shape)
                             for y in self.y.T]
        self.drug_mass = np.asarray(self.counts.sum(axis=0)).ravel()
        self.drug_outcomes = np.column_stack([np.asarray(matrix.sum(axis=0)).ravel()
                                              for matrix in self.outcome_sums])
        self.train_support_levels = int(frame.train_event_support.nunique())
        self.events = int(frame.event.nunique())
        self.fragment_levels = int(drug_rows.fragment_types.nunique())

    def covariance(self, multipliers):
        n_draws, n_drugs = multipliers.shape
        n_features = self.x.shape[1]
        weighted_x = multipliers.T[:, :, None] * self.x[:, None, :]
        strata_x = (self.counts @ weighted_x.reshape(n_drugs, -1)).reshape(
            self.stratum_count, n_draws, n_features).transpose(1, 0, 2)
        strata_y = np.stack([(matrix @ multipliers.T).T for matrix in self.outcome_sums], axis=2)
        normalizer = np.sqrt((self.counts @ multipliers.T).T)[:, :, None]
        strata_x /= normalizer
        strata_y /= normalizer
        total_xx = np.einsum('bd,di,dj->bij', multipliers * self.drug_mass, self.x, self.x,
                             optimize=True)
        total_xy = np.einsum('bd,di,dj->bij', multipliers, self.x, self.drug_outcomes,
                             optimize=True)
        centered_xx = total_xx - strata_x.transpose(0, 2, 1) @ strata_x
        centered_xy = total_xy - strata_x.transpose(0, 2, 1) @ strata_y
        return centered_xx, centered_xy


def estimate(frame, exposure, strata, pair_weight, rng, replicates, *, adjusters=(), exposure_step=None):
    if frame.empty or frame[exposure].nunique() < 2 or frame.drug.nunique() < 2:
        return {'status': 'insufficient exposure or drug support', 'pairs': len(frame),
                'drugs': int(frame.drug.nunique())}
    moments = ClusterMoments(frame, exposure, strata, pair_weight, adjusters, exposure_step)
    point_xx, point_xy = moments.covariance(np.ones((1, moments.drug_count)))
    eigenvalues, eigenvectors = np.linalg.eigh(point_xx[0])
    identifiable = eigenvalues > 1e-10 * max(eigenvalues[-1], 1)
    basis = eigenvectors[:, identifiable]
    exposure_direction = basis[0]
    if 1 - exposure_direction @ exposure_direction > 1e-8:
        return {'status': 'exposure is collinear with controls', 'pairs': len(frame),
                'drugs': moments.drug_count, 'strata': moments.stratum_count}

    def coefficients(xx, xy):
        reduced_xx = basis.T @ xx @ basis
        reduced_xy = basis.T @ xy
        return exposure_direction @ np.linalg.solve(reduced_xx, reduced_xy)

    point = coefficients(point_xx, point_xy)[0]
    # One positive exponential weight per held-out drug. Normalizing the weights
    # would leave coefficients unchanged, so this has Dirichlet bootstrap proportions.
    weights = rng.exponential(size=(replicates, moments.drug_count))
    draws = []
    for batch in np.array_split(weights, (replicates + 15) // 16):
        draws.append(coefficients(*moments.covariance(batch)))
    lower, upper = np.quantile(np.vstack(draws), [0.025, 0.975], axis=0)
    return dict(
        status='estimated', pairs=len(frame), drugs=moments.drug_count,
        events=moments.events, strata=moments.stratum_count, fragment_levels=moments.fragment_levels,
        unique_train_event_frequencies=moments.train_support_levels,
        stratum_columns=strata, weighting='pair_equal' if pair_weight else 'unseen_drug_equal',
        rank=int(identifiable.sum()), control_columns=moments.x.shape[1]-1,
        exposure_step=exposure_step if exposure_step is not None else (0.10 if exposure == 'novelty' else 1),
        adjusters=list(adjusters),
        effects={name: dict(estimate_pp=float(point[i]*100),
                            interval_pp=[float(lower[i]*100), float(upper[i]*100)])
                 for i, name in enumerate(OUTCOMES)},
    )


def regression(frame, seed, replicates=1000):
    """Return P1.4.3 associations after adjustment, with unseen-drug intervals."""
    if replicates < 1:
        raise ValueError('replicates must be positive')
    frame = frame.loc[frame.group.isin(['G1a', 'G1b', 'G2'])].copy()
    if not np.isfinite(frame[[*OUTCOMES, 'heavy_atoms', 'fragment_types', 'novelty']]).all().all():
        raise ValueError('Regression requires finite novelty, structure, and outcomes')
    if not frame.novelty.between(0, 1).all():
        raise ValueError('Novelty fraction must be in [0, 1]')
    if frame[['drug', 'event', 'cold_role', 'partner', 'complete_combo_novel']].isna().any().any():
        raise ValueError('Regression requires complete cluster and event information')
    frame['complete_combo_novel'] = frame.complete_combo_novel.astype(int)
    rng = np.random.default_rng(4731 + seed)
    result = {}
    for name, exposure, sample in [
        ('pair_novelty', 'novelty', frame),
        ('complete_novelty_G1_only', 'complete_combo_novel', frame[frame.group.isin(['G1a', 'G1b'])]),
    ]:
        primary_strata = ['event', 'cold_role']
        strict_strata = primary_strata + ['partner']
        strict = sample.groupby(strict_strata)[exposure].transform('nunique') > 1
        result[name] = dict(
            adjusted=estimate(sample, exposure, primary_strata, False, rng, replicates),
            pair_weighted=estimate(sample, exposure, primary_strata, True, rng, replicates),
            exact_partner=estimate(sample[strict], exposure, strict_strata, False, rng, replicates),
        )
    return dict(replicates=replicates, bootstrap='positive exponential multiplier per unseen drug',
                methods='Linear probability and probability regression, exact event-role intercepts, '
                        'fragment-count indicators, linear heavy-atom count. Partner sensitivity uses '
                        'event-role-partner strata with varying exposure. Effects are in percentage points.',
                analyses=result)
