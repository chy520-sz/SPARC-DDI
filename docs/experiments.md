# Reproducing SPARC-DDI experiments

## Research data and experiment prerequisites

This source release excludes DrugBank records, graph caches, external projects, training archives and checkpoints. Obtain data under the applicable access terms. Use the same row order and preprocessing as the archived runs.

- Put the [HDN graph cache](https://github.com/jcsun-00/DrugBank) at `drugbank_test/DrugBank/id_data_dict_dsn_full_connect.pkl`.
- Set `SA_DDI_DIR` to the DrugBank directory of the local 86-class SA-DDI adaptation, defaulting to `external/SA-DDI/drugbank`. The scripts expect `dataset.py` with `load_drug_type_data` and `split_single_cold_drug_types`, `metrics.py` with `compute_type_metrics`, `data/drugbank.tab` and `data/preprocessed/drugbank/drug_data.pkl`.
- B12 reads Bio2RDF `entity2id.txt` and `networks.txt` through the source manifest at `save/ddi86/p8-mechanism/fusion-confirmation/protocol.json`. Its target vocabulary and projection are fit on training drugs.
- The paper scripts use CUDA and prior stage outputs under `save/ddi86/`. They check frozen split manifests, source hashes and paths, including the graph location. A fresh clone needs the matching external code, data and experiment archives for full reproduction. Additional comparison scripts depend on their respective external backbones.

## Experiment entry points

Audit the split after preparing the graph cache and SA-DDI inputs.

```bash
python -m sparc_ddi baseline --audit-only --seeds 42 1002 1005
```

The following commands illustrate individual stages with their prerequisites already in place. Stage 6 uses the frozen three-seed baselines, B12 outer training scores, earlier ablation outputs and inner split manifests. Stage 7 requires Stage 6 calibration artifacts. Stages 8 and 9 also read archived comparison scores and checkpoints.

```bash
python -m sparc_ddi train --arm b12 --seed 42
python -m sparc_ddi calibrate --run-all
python -m sparc_ddi evaluate --run-all
python -m sparc_ddi analysis --compute-only
python -m sparc_ddi explain --part all
```

The first command shows one outer training run. Use seeds 42, 1002 and 1005 for the paper protocol. Fit the prior and gate on the inner cold validation split before scoring the outer test set.

## Experiment versions

The paper model uses Stage 7 continuous Sigmoid fusion. Stage 6 fits the role prior and a piecewise gate for comparison. The numbered scripts in [drugbank_test](../drugbank_test/) keep their original names for command-line compatibility and source checks. New training runs also fingerprint the extracted model package. Use the matching source revision for historical manifests. Run each stage in a separate output workspace when changing source revisions.
