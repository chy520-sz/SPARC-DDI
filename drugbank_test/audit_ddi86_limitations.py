"""Audit chemistry, mechanism coverage, and class labels on frozen DDI86 predictions."""

import argparse
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, f1_score

from audit_cross_model_chemical import ARCHIVES, chemistry, drug_ids, group_test_drugs, load_frozen
from audit_fragment_novelty_adjusted import point_summary
from audit_p42_repeat import read_json
from p14_aligned_metrics import compare_groups, paired_group_changes
from p1_group_metrics import cluster_counts, interval
from p8_mechanism_sources import bio2rdf, file_inventory, fingerprint
from train_ddi86 import SA_DDI, audit_split, write_json
from train_p10_confirmation import P10, reserve_cohorts
from train_p84_confirmation import pair_keys


CLASSES = np.arange(86)
ROLES = ('target', 'enzyme', 'transporter')
FORMAL = ARCHIVES / 'single-cold/formal-50e-p10-fast-20261121-095500-527/run-7215ce69e6e4'
DATA_ROOT = ARCHIVES.parents[3]
RISE = Path('RISE-DDI-main/RISE-DDI-main/data')
COLD_XML = Path('ColdDDI-NeurIPS2026-main/ColdDDI-NeurIPS2026-main/data/public/drugbank_toy.xml')
TWOSIDES = Path('DDI-Bench-main/DDI-Bench-main/DDI_Ben/EmerGNN/TWOSIDES/data')


def point_metrics(frame, probabilities, groups):
    labels = frame.event.to_numpy()
    return point_summary(frame.assign(group=groups, correct=probabilities.argmax(1) == labels,
                                      true_probability=probabilities[np.arange(len(frame)), labels]), probabilities)


def mechanism_groups(frame, profiles, catalog):
    result = frame.copy()
    for role in ROLES:
        result[role] = result.drug.map(lambda drug: len(profiles[f'bio2rdf_{role}'].get(drug, ())))
    result['annotated_channels'] = result[list(ROLES)].gt(0).sum(axis=1)
    result['annotation'] = np.where(result.annotated_channels.gt(0), 'annotated', 'no_annotation')
    result['mapped'] = result.drug.isin(catalog)
    if (result.annotation.eq('annotated') & ~result.mapped).any():
        raise ValueError('Annotated drug missing from source catalog')
    return result


def adjusted_accuracy(frame, predicted, seed, replicates):
    """Standardize accuracy to the pooled mix of shared chemistry × event × role cells."""
    cells, keys = pd.factorize(pd.MultiIndex.from_frame(frame[['group', 'event', 'cold_role']]))
    group_idx = [np.flatnonzero(frame.annotation.eq(group)) for group in ('annotated', 'no_annotation')]
    shared = np.intersect1d(cells[group_idx[0]], cells[group_idx[1]])
    if not len(shared):
        return None
    correct = predicted == frame.event.to_numpy()
    weights = np.bincount(cells, minlength=len(keys))[shared].astype(float)
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    draws, cohorts = [], []
    for idx in group_idx:
        idx = idx[np.isin(cells[idx], shared)]
        drugs, inverse = np.unique(frame.drug.to_numpy()[idx], return_inverse=True)
        columns = np.searchsorted(shared, cells[idx])
        bootstrap = np.vstack([np.ones(len(drugs)), rng.exponential(size=(replicates, len(drugs)))])
        total = cluster_counts(inverse, columns, len(drugs), len(shared))
        success = cluster_counts(inverse[correct[idx]], columns[correct[idx]], len(drugs), len(shared))
        draws.append(((bootstrap @ success) / (bootstrap @ total)) @ weights)
        cohorts.append(dict(rows=len(idx), drugs=len(drugs)))
    delta = draws[0] - draws[1]
    return dict(shared_cells=len(shared), cohorts=cohorts, annotated=interval(draws[0][0], draws[0][1:]),
                no_annotation=interval(draws[1][0], draws[1][1:]), difference=interval(delta[0], delta[1:]))


def mechanism_metrics(frame, probabilities, seed, replicates):
    annotated = frame.assign(group=frame.annotation)
    g3 = frame.group.eq('G3').to_numpy()
    pred = probabilities.argmax(1)
    mapped = frame.mapped.to_numpy()
    return dict(
        coverage=point_metrics(frame, probabilities, frame.annotation),
        coverage_by_channel_count=point_metrics(frame, probabilities, frame.annotated_channels.astype(str)),
        coverage_by_channel={role: point_metrics(frame, probabilities,
                                                 np.where(frame[role].gt(0), 'annotated', 'no_annotation'))
                             for role in ROLES},
        unmapped_drugs=int(frame.loc[~mapped, 'drug'].nunique()), unmapped_rows=int((~mapped).sum()),
        event_standardized=compare_groups(annotated, probabilities, 'annotated', 'no_annotation', seed,
                                          standardize_events=True, replicates=replicates),
        g3_event_standardized=compare_groups(annotated.loc[g3], probabilities[g3], 'annotated', 'no_annotation',
                                             seed + 1, standardize_events=True, replicates=replicates),
        adjusted_accuracy=adjusted_accuracy(frame, pred, seed + 2, replicates),
        mapped_only_adjusted_accuracy=adjusted_accuracy(frame.loc[mapped], pred[mapped], seed + 3, replicates))


def class_metrics(frame, train, probabilities, templates, out, seed, replicates):
    labels = frame.event.to_numpy()
    pred = probabilities.argmax(1)
    matrix = confusion_matrix(labels, pred, labels=CLASSES)
    support = matrix.sum(axis=1)
    training = np.bincount(train.Y, minlength=len(CLASSES))
    lower, upper = np.quantile(training, [.25, .75])
    bands = np.where(training <= lower, 'tail', np.where(training >= upper, 'head', 'middle'))
    normalized = np.divide(matrix, support[:, None], out=np.zeros(matrix.shape, dtype=float), where=support[:, None] > 0)
    recall = normalized.diagonal()
    table = pd.DataFrame(dict(ddi_type=CLASSES + 1, description=templates.reindex(CLASSES + 1).to_numpy(),
                              training_rows=training, test_rows=support, predicted_rows=matrix.sum(axis=0),
                              correct=matrix.diagonal(), recall=np.where(support > 0, recall, np.nan),
                              test_cold_drugs=frame.groupby('event').drug.nunique().reindex(CLASSES, fill_value=0),
                              frequency_group=bands))
    table.to_csv(out/'class-metrics.csv', index=False)
    for name, values in [('confusion-counts', matrix), ('confusion-rate', normalized)]:
        pd.DataFrame(values, index=CLASSES + 1, columns=CLASSES + 1).rename_axis('true_type').to_csv(out/f'{name}.csv')
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    pairs = pd.DataFrame(np.argwhere(errors > 0), columns=['truth', 'prediction'])
    idx = tuple(pairs.to_numpy().T)
    pairs = pairs.assign(count=errors[idx], share_of_true_class=normalized[idx])
    pairs[['truth', 'prediction']] += 1
    pairs.sort_values(['count', 'truth', 'prediction'], ascending=[False, True, True]).to_csv(
        out/'confusion-errors.csv', index=False)
    correct = labels == pred
    typed_pairs = frame[['head', 'tail', 'event']].drop_duplicates()
    known_types = pd.MultiIndex.from_frame(typed_pairs)
    acceptable = pd.MultiIndex.from_frame(frame[['head', 'tail']].assign(event=pred)).isin(known_types)
    multilabel = frame.groupby(['head', 'tail']).event.transform('nunique').gt(1).to_numpy()
    drugs, inverse = np.unique(frame.drug, return_inverse=True)
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(len(drugs)), rng.exponential(size=(replicates, len(drugs)))])
    true_mass = weights @ cluster_counts(inverse, labels, len(drugs), len(CLASSES))
    correct_mass = weights @ cluster_counts(inverse[correct], labels[correct], len(drugs), len(CLASSES))
    recalls = np.divide(correct_mass, true_mass, out=np.zeros_like(true_mass), where=true_mass > 0)
    summary, band_draws = {}, {}
    for band in ('tail', 'middle', 'head'):
        classes = bands == band
        supported = classes & (support > 0)
        averages = recalls[:, supported].mean(axis=1)
        band_draws[band] = averages
        summary[band] = dict(classes=int(classes.sum()), observed_test_classes=int(supported.sum()),
                             training_rows=int(training[classes].sum()), test_rows=int(support[classes].sum()),
                             zero_recall_classes=(np.flatnonzero(supported & (recall == 0)) + 1).tolist(),
                             macro_recall=interval(averages[0], averages[1:]))
    gap = band_draws['head'] - band_draws['tail']
    supported = support > 0
    return dict(train_min=int(training.min()), train_max=int(training.max()), train_quartile_cutoffs=[lower, upper],
                bands=summary, head_minus_tail=interval(gap[0], gap[1:]),
                support_recall_spearman=float(spearmanr(training[supported], recall[supported]).statistic),
                wrong_tail_predictions_to_head=int(errors[np.ix_(bands == 'tail', bands == 'head')].sum()),
                wrong_tail_predictions=int(errors[bands == 'tail'].sum()),
                multilabel=dict(rows=int(multilabel.sum()), directed_pairs=int(
                    frame.loc[multilabel, ['head', 'tail']].drop_duplicates().shape[0]),
                    correct_as_labeled=int((correct & multilabel).sum()),
                    correct_if_any_observed_type_accepted=int((acceptable & multilabel).sum())),
                top_confusions=pairs.sort_values(['count', 'truth', 'prediction'], ascending=[False, True, True])
                .head(10).to_dict('records'))


def kegg_positive_pairs(root):
    entities = pd.read_csv(root/'entity2id.txt', sep='\t', skiprows=1, names=['name', 'node'])
    names = entities.set_index('node').name
    kegg_ids = names.str.extract(r'^<http://bio2rdf\.org/kegg:(D\d{5})>$', expand=False).dropna()
    db_ids = names.str.extract(r'^<http://bio2rdf\.org/drugbank:(DB\d{5})>$', expand=False).dropna()
    edges = pd.read_csv(root/'networks.txt', sep=r'\s+', header=None, names=['head', 'tail', 'relation'])
    xrefs = edges.loc[edges['head'].isin(kegg_ids.index) & edges['tail'].isin(db_ids.index)]
    predicates = xrefs.relation.unique().tolist()
    if predicates != [14] or '<http://bio2rdf.org/kegg_vocabulary:x-drugbank>' not in set(names):
        raise ValueError(f'Unexpected KEGG-to-DrugBank cross-reference schema: {predicates}')
    xrefs = xrefs[['head', 'tail']].drop_duplicates()
    unique = xrefs.loc[~xrefs['head'].duplicated(keep=False) & ~xrefs['tail'].duplicated(keep=False)]
    mapping = unique.set_index('head')['tail'].map(db_ids)
    ddi = pd.read_csv(root/'ddi.txt', sep=r'\s+', header=None, names=['head', 'tail', 'relation', 'positive'])
    positive = ddi.loc[ddi.positive.eq(1)]
    if not positive[['head', 'tail']].isin(kegg_ids.index).all().all():
        raise ValueError('A positive KEGG interaction endpoint is not a KEGG drug')
    mapped = positive[['head', 'tail']].apply(lambda column: column.map(mapping)).dropna()
    mapped = mapped.set_axis(['ID1', 'ID2'], axis=1)
    return pair_keys(mapped).unique(), set(mapping), dict(
        positive_rows=len(positive), mapped_positive_rows=len(mapped), direct_xrefs=len(xrefs),
        one_to_one_xrefs=len(unique), positive_relation_ids=sorted(positive.relation.unique().tolist()))


def drugbank_snapshot_labels(path, templates):
    root = ElementTree.parse(path).getroot()
    ns = {'d': 'http://www.drugbank.ca'}
    assertions, labels = set(), defaultdict(set)
    for drug in root.findall('d:drug', ns):
        first_id = drug.findtext("d:drugbank-id[@primary='true']", namespaces=ns)
        first_name = drug.findtext('d:name', namespaces=ns)
        for interaction in drug.findall('d:drug-interactions/d:drug-interaction', ns):
            second_id = interaction.findtext('d:drugbank-id', namespaces=ns)
            second_name = interaction.findtext('d:name', namespaces=ns)
            description = interaction.findtext('d:description', namespaces=ns)
            if not all((first_id, second_id, first_name, second_name, description)):
                continue
            pair = tuple(sorted((first_id, second_id)))
            assertions.add(pair)
            normalized = ' '.join(description.casefold().split())
            for one, two in ((first_name, second_name), (second_name, first_name)):
                for event, template in templates.items():
                    text = re.sub(r'#Drug([12])', lambda match: one if match[1] == '1' else two, template)
                    if ' '.join(text.casefold().split()) == normalized:
                        labels[pair].add(event)
    return assertions, labels, dict(exported_on=root.get('exported-on'), drugbank_version=root.get('version'),
                                    sample_drug_records=len(root.findall('d:drug', ns)))


def twosides_positive_pairs(root, cohorts, out):
    paths = [root/'id2drug.json', *(root/'S0'/f'{split}_ddi.txt' for split in ('train', 'valid', 'test'))]
    xrefs = {node: info['db'] for node, info in read_json(paths[0]).items()
             if isinstance(info.get('db'), str) and re.fullmatch(r'DB\d{5}', info['db'])}
    duplicated = pd.Series(list(xrefs.values())).value_counts().loc[lambda counts: counts > 1].index
    xrefs = {node: db for node, db in xrefs.items() if db not in duplicated}
    mapped_ids = set(xrefs.values())
    positives = set()
    for path in paths[1:]:
        with path.open(encoding='utf8') as source:
            for line in source:
                head, tail, _, positive = line.split()
                if positive == '1' and head in xrefs and tail in xrefs:
                    positives.add(tuple(sorted((xrefs[head], xrefs[tail]))))
    totals = {}
    for cohort, rows in cohorts.items():
        pairs = set(pair_keys(rows))
        common = pairs & positives
        totals[cohort] = dict(mappable_pairs=sum(a in mapped_ids and b in mapped_ids for a, b in pairs),
                              positive_overlap=len(common))
        if cohort == 'all':
            pd.DataFrame(sorted(common), columns=['drug_a', 'drug_b']).to_csv(
                out/'twosides-positive-overlap.csv', index=False)
    return dict(files=file_inventory(paths), one_to_one_drugs=len(xrefs), mapped_positive_pairs=len(positives),
                cohorts=totals, comparison_scope='Undirected positive-record overlap in DDI-Ben TWOSIDES S0. '
                                                'The local event dictionaries did not establish a reliable label crosswalk.')


def source_agreement(raw, tests, templates, root, out):
    kegg = root/RISE/'kegg'
    xml = root/COLD_XML
    kegg_pairs, kegg_mapped_ids, kegg_info = kegg_positive_pairs(kegg)
    kegg_set = set(kegg_pairs)
    xml_pairs, xml_labels, xml_info = drugbank_snapshot_labels(xml, templates)
    data = raw.assign(pair=pair_keys(raw).to_flat_index())
    keys = set(data.pair)
    xml_overlap = keys & xml_pairs
    by_pair = data.groupby('pair').Y.agg(set)
    comparisons = []
    for pair in sorted(xml_overlap & xml_labels.keys()):
        benchmark = by_pair.loc[[pair]].iloc[0]
        snapshot = xml_labels[pair]
        comparisons.append(dict(drug_a=pair[0], drug_b=pair[1],
                                benchmark_types='|'.join(map(str, sorted(benchmark))),
                                snapshot_types='|'.join(map(str, sorted(snapshot))),
                                exact_match=benchmark == snapshot, any_match=bool(benchmark & snapshot)))
    matched = pd.DataFrame(comparisons)
    matched.to_csv(out/'drugbank-snapshot-label-comparison.csv', index=False)
    cohorts = {'all': raw, **tests}
    counts = {}
    for name, cohort in cohorts.items():
        pairs = set(pair_keys(cohort))
        common = pairs & kegg_set
        xml_cohort = matched.loc[[p in pairs for p in zip(matched.drug_a, matched.drug_b)]]
        counts[name] = dict(benchmark_pairs=len(pairs),
                            kegg_mappable_pairs=sum(a in kegg_mapped_ids and b in kegg_mapped_ids for a, b in pairs),
                            kegg_positive_overlap=len(common), xml_positive_overlap=len(pairs & xml_pairs),
                            xml_template_comparable=len(xml_cohort), xml_exact_label_set=int(xml_cohort.exact_match.sum()),
                            xml_any_label_match=int(xml_cohort.any_match.sum()))
    pd.DataFrame(sorted(keys & kegg_set), columns=['drug_a', 'drug_b']).to_csv(out/'kegg-positive-overlap.csv', index=False)
    directed = raw.groupby(['ID1', 'ID2']).Y.agg(set)
    ambiguous = directed.loc[directed.str.len() > 1]
    ambiguous.map(lambda values: '|'.join(map(str, sorted(values)))).rename('types').to_csv(
        out/'drugbank-multilabel-pairs.csv')
    return dict(input_files=file_inventory((kegg/'entity2id.txt', kegg/'networks.txt', kegg/'ddi.txt', xml)),
                kegg=kegg_info | {'mapped_positive_unique_pairs': len(kegg_pairs),
                                  'comparison_scope': 'Undirected positive pairs with one-to-one curated ID cross-references.'},
                xml=xml_info | {'positive_unique_pairs': len(xml_pairs), 'template_mapped_pairs': len(xml_labels),
                                'comparison_scope': 'Exact normalized template with both textual drug placements tried; compare unordered sets of original 1–86 type IDs.'},
                twosides=twosides_positive_pairs(root/TWOSIDES, cohorts, out),
                cohorts=counts, benchmark_directed_pairs=len(directed), benchmark_multilabel_directed_pairs=len(ambiguous),
                benchmark_multilabel_unordered_pairs=int(by_pair.str.len().gt(1).sum()))


def plot_diagnostics(out, distribution, cohorts):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), layout='constrained')
    models = [(cohorts[name]['models'][model], label) for name, model, label in (
        ('split-0', 'HDN-DDI', 'HDN · split 0'), ('split-1', 'HDN-DDI', 'HDN · split 1'),
        ('p10-confirmation', 'HDN-DDI+P10', 'HDN + P10 · confirmation'))]
    colors = ('#2563a6', '#bc5c14', '#137b65')
    axes[0].plot(np.arange(1, 87), np.sort(distribution)[::-1], color='#364152', linewidth=2)
    axes[0].set(yscale='log', xlabel='DDI class rank', ylabel='DrugBank records', title='Class frequency')
    for color, (model, label) in zip(colors, models):
        chemical = [100*group['f1'] for group in model['chemical']]
        axes[1].plot(range(3), chemical, 'o-', label=label, color=color)
        bands = model['classes']['bands']
        recall = [100*bands[band]['macro_recall']['estimate'] for band in ('tail', 'middle', 'head')]
        axes[2].plot(range(3), recall, 'o-', color=color)
    axes[1].set(xticks=[0, 1, 2], xticklabels=['G1', 'G2', 'G3'], ylabel='Macro-F1 (%)',
                ylim=(30, 90), title='Chemical similarity')
    axes[1].legend(loc='lower left', frameon=False, fontsize=8)
    axes[2].set(xticks=[0, 1, 2], xticklabels=['Tail', 'Middle', 'Head'], ylabel='Macro recall (%)',
                ylim=(40, 80), title='Recall by training frequency')
    for axis in axes:
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.22)
    fig.savefig(out/'diagnostics.png', dpi=180)
    plt.close(fig)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    raw_path = SA_DDI/'data/drugbank.tab'
    raw = pd.read_csv(raw_path, sep='\t', usecols=['ID1', 'ID2', 'Y', 'Map'])
    templates = raw[['Y', 'Map']].drop_duplicates().set_index('Y').Map
    baseline, manifest = reserve_cohorts()
    if manifest != read_json(P10/'split-lock.json'):
        raise ValueError('P10 cohort differs from its lock')
    from dataset import load_drug_type_data, split_single_cold_drug_types

    rows, _, _ = load_drug_type_data(raw_path, SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    fingerprints, sizes = chemistry(drug_ids(rows))
    knowledge, knowledge_source, _ = bio2rdf(args.data_root/RISE/'drugbank')
    profiles = {name: channel['profiles'] for name, channel in knowledge.items()}
    catalog = knowledge['bio2rdf_target']['catalog']
    tests, evaluated = {}, {}
    for seed in (0, 1):
        split, source = split_single_cold_drug_types(rows, seed)
        train, _, test = split
        if audit_split(split, source) != read_json(FORMAL/f'seed-{seed}/split.json'):
            raise ValueError(f'Development cohort {seed} differs from its lock')
        folder = ARCHIVES/f'granularity-long/split-{seed}/init-{seed}/B'
        prob = load_frozen(folder/'scores.npz', test)
        expected = read_json(folder/'metrics.json')['test']['F1']
        np.testing.assert_allclose(f1_score(test.Y, prob.argmax(1), average='macro'), expected, atol=1e-8)
        cohort = f'split-{seed}'
        tests[cohort] = test
        evaluated[cohort] = (train, test, {'HDN-DDI': prob}, folder/'scores.npz')
    with np.load(P10/'test-scores.npz') as archive:
        test = baseline['test']
        for field, expected in [('row', test.index), ('head', test.ID1), ('tail', test.ID2), ('y', test.Y)]:
            np.testing.assert_array_equal(archive[field], expected)
        evaluated['p10-confirmation'] = (baseline['train'], test,
                                         {'HDN-DDI': archive['hdn'], 'HDN-DDI+P10': archive['fixed_fallback']},
                                         P10/'test-scores.npz')
        expected = read_json(P10/'test-results.json')['result']['all']['metrics']
        for key in ('hdn', 'fixed_fallback'):
            actual = f1_score(test.Y, archive[key].argmax(1), labels=CLASSES, average='macro', zero_division=0)
            np.testing.assert_allclose(actual * 100, expected[key]['macro_f1'], atol=2e-4)
        tests['p10-confirmation'] = test
        p10_drugs, p10_groups = archive['cold_drug'], archive['group']
    source_results = source_agreement(raw, tests, templates, args.data_root, args.out)
    write_json(args.out/'source-agreement.json', source_results)
    distribution = raw.Y.value_counts().reindex(CLASSES + 1)
    pd.DataFrame(dict(ddi_type=CLASSES + 1, rows=distribution.to_numpy(),
                      description=templates.reindex(CLASSES + 1).to_numpy())).to_csv(args.out/'all-class-distribution.csv', index=False)
    results = dict(cohorts={}, source_agreement=source_results,
                   source_dataset=fingerprint(raw_path),
                   mechanisms=knowledge_source, replicates=args.replicates)
    for i, (cohort, (train, test, models, archive)) in enumerate(evaluated.items()):
        frame, _ = group_test_drugs(train, test, fingerprints, sizes)
        if cohort == 'p10-confirmation':
            np.testing.assert_array_equal(p10_drugs, frame.drug)
            np.testing.assert_array_equal(p10_groups, frame.group)
        frame['event'] = test.Y.to_numpy()
        frame['head'], frame['tail'] = test.ID1.to_numpy(), test.ID2.to_numpy()
        frame['train_event_support'] = np.bincount(train.Y, minlength=len(CLASSES))[frame.event]
        frame = mechanism_groups(frame, profiles, catalog)
        cohort_dir = args.out/cohort
        cohort_dir.mkdir(exist_ok=True)
        frame.drop_duplicates('drug').drop(columns=['row', 'partner', 'head', 'tail', 'cold_role', 'event',
                                                    'train_event_support']).to_csv(cohort_dir/'cold-drug-groups.csv', index=False)
        results['cohorts'][cohort] = dict(training_rows=len(train), test_rows=len(test), cold_drugs=int(frame.drug.nunique()),
                                          archive=file_inventory((archive,))[0], models={})
        for model, prob in models.items():
            print(f'Evaluating {cohort} / {model}', flush=True)
            if prob.shape != (len(test), len(CLASSES)) or not np.isfinite(prob).all() or (prob < 0).any():
                raise ValueError(f'Invalid probabilities for {cohort} / {model}')
            np.testing.assert_allclose(prob.sum(axis=1), 1, atol=2e-6, rtol=0)
            target = cohort_dir/model
            target.mkdir(exist_ok=True)
            seed = 341 + 10*i
            result = dict(
                chemical=point_metrics(frame, prob, frame.group),
                chemical_common_events=compare_groups(frame, prob, 'G1', 'G3', seed,
                                                       standardize_events=True, replicates=args.replicates),
                mechanism=mechanism_metrics(frame, prob, seed + 1, args.replicates),
                classes=class_metrics(frame, train, prob, templates, target, seed + 2, args.replicates))
            write_json(target/'metrics.json', result)
            results['cohorts'][cohort]['models'][model] = result
        if 'HDN-DDI+P10' in models:
            results['cohorts'][cohort]['p10_minus_hdn_by_annotation'] = paired_group_changes(
                frame.assign(group=frame.annotation), models['HDN-DDI+P10'], models['HDN-DDI'],
                421, args.replicates)
    write_json(args.out/'summary.json', results)
    plot_diagnostics(args.out, distribution, results['cohorts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ARCHIVES/'three-diagnostics')
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--replicates', type=int, default=1000)
    run(parser.parse_args())
