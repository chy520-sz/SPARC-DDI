# SPARC-DDI

**Semi-Parametric Role-Aware Cross-Modal Learning for Directed Drug–Drug Interaction Prediction in Cold-Start Settings**

SPARC-DDI predicts one of 86 interaction events for an ordered pair with exactly one unseen drug. It combines a target-aware HDN encoder, a role-conditioned prior for the known partner, and a vote from chemically similar training drugs paired with the same partner in the same direction.

## Quick start

Use Python 3.11 in a clean environment. Install PyTorch 2.6.0 for your hardware first. The original training runs used CUDA 12.4. The synthetic check runs on CPU.

```bash
python -m pip install -r requirements.txt
python drugbank_test/smoke_sparc.py
```

The check runs the six-layer encoder and 86-class decoder on synthetic graphs, including an unavailable target profile. It exercises calibration, directed retrieval and the fallback when the partner has no history in the requested role. The weights are synthetic. This checks the computation, not predictive performance.

## Paper implementation

Run commands from the repository root. The experiment filenames retain their original stage numbers. The final model is called **Sigmoid** in the evaluation code.

| Component | Implementation |
| --- | --- |
| HDN backbone and RESCAL | [models.py](drugbank_test/models.py), [layers.py](drugbank_test/layers.py) |
| MMCA (B12), missing-target alignment and modality dropout | [AnchorHDN and Assets](drugbank_test/run_v2_race_b_v3.py) |
| DRAP (C13), role counts and prior | [known_partner_counts and shift](drugbank_test/run_v2_stage5d_summary.py) |
| SDCR-Gate, directed retrieval and calibration | [directed_votes and role_probability](drugbank_test/run_v2_stage6_unified_ours.py) |
| Continuous gate and ablations | [fit_sigmoid and sigmoid_fuse](drugbank_test/run_v2_stage7_plan_b_hardening.py) |
| Slices, calibration and sensitivity | [Stage 8](drugbank_test/run_v2_stage8_analysis.py) |
| Shapley, deletion, sufficiency and statistical tests | [Stage 9](drugbank_test/run_v2_stage9_interpretability_stats.py) |

## Research data and experiment prerequisites

This source release excludes DrugBank records, graph caches, external projects, training archives and checkpoints. Obtain data under the applicable access terms. Use the same row order and preprocessing as the archived runs.

- Put the [HDN graph cache](https://github.com/jcsun-00/DrugBank) at `drugbank_test/DrugBank/id_data_dict_dsn_full_connect.pkl`.
- Set `SA_DDI_DIR` to the DrugBank directory of the local 86-class SA-DDI adaptation, defaulting to `external/SA-DDI/drugbank`. The scripts expect `dataset.py` with `load_drug_type_data` and `split_single_cold_drug_types`, `metrics.py` with `compute_type_metrics`, `data/drugbank.tab` and `data/preprocessed/drugbank/drug_data.pkl`.
- B12 reads Bio2RDF `entity2id.txt` and `networks.txt` through the source manifest at `save/ddi86/p8-mechanism/fusion-confirmation/protocol.json`. Its target vocabulary and projection are fit on training drugs.
- The paper scripts use CUDA and prior stage outputs under `save/ddi86/`. They check frozen split manifests, source hashes and paths, including the graph location. A fresh clone needs the matching external code, data and experiment archives for full reproduction. Additional comparison scripts depend on their respective external backbones.

## Experiment entry points

Audit the split after preparing the graph cache and SA-DDI inputs.

```bash
python drugbank_test/train_ddi86.py --audit-only --seeds 42 1002 1005
```

The following commands illustrate individual stages with their prerequisites already in place. Stage 6 uses the frozen three-seed baselines, B12 outer training scores, earlier ablation outputs and inner split manifests. Stage 7 requires Stage 6 calibration artifacts. Stages 8 and 9 also read archived comparison scores and checkpoints.

```bash
python drugbank_test/run_v2_race_b_v3.py --arm b12 --seed 42
python drugbank_test/run_v2_stage6_unified_ours.py --run-all
python drugbank_test/run_v2_stage7_plan_b_hardening.py --run-all
python drugbank_test/run_v2_stage8_analysis.py --compute-only
python drugbank_test/run_v2_stage9_interpretability_stats.py --part all
```

The first command shows one outer training run. Use seeds 42, 1002 and 1005 for the paper protocol. Fit the prior and gate on the inner cold validation split before scoring the outer test set.

## Attribution

The backbone builds on [HDN-DDI by Jinchen Sun and Haoran Zheng](https://doi.org/10.1186/s12859-025-06052-0). The original [MIT license](LICENSE) is retained. The single-drug cold-start setup follows [SA-DDI](https://pmc.ncbi.nlm.nih.gov/articles/PMC9337739/).
