# SPARC-DDI

**Semi-Parametric Role-Aware Cross-Modal Learning for Directed Drug–Drug Interaction Prediction in Cold-Start Settings**

SPARC-DDI predicts one of 86 interaction events for an ordered pair with exactly one unseen drug. It combines a target-aware HDN encoder, a role-conditioned prior for the known partner, and a vote from chemically similar training drugs paired with the same partner in the same direction.

## Model

| Paper component | Code | Purpose |
| --- | --- | --- |
| A · Directed retrieval | [retrieval.py](sparc_ddi/retrieval.py) | Find similar training drugs paired with the same partner in the same direction. |
| B · MMCA | [encoder.py](sparc_ddi/encoder.py) · [targets.py](sparc_ddi/targets.py) | Align structure and target profiles at the six virtual-node readouts. |
| C · DRAP | [prior.py](sparc_ddi/prior.py) | Calibrate event probabilities using the known partner's role. |
| SDCR-Gate | [fusion.py](sparc_ddi/fusion.py) | Increase retrieval weight with chemical similarity and fall back to B+C if no match exists. |

The [backbone](sparc_ddi/backbone.py) uses [graph attention and RESCAL](sparc_ddi/layers.py). See [batching](sparc_ddi/batching.py), [model defaults](sparc_ddi/config.py), [training](sparc_ddi/training.py) and [evaluation](sparc_ddi/evaluation.py) for the supporting code.

## Quick start

Use Python 3.11 in a clean environment. Install PyTorch 2.6.0 for your hardware first. The original training runs used CUDA 12.4. The synthetic check runs on CPU.

```bash
python -m pip install -r requirements.txt
python -m sparc_ddi smoke
```

The check runs the six-layer encoder and 86-class decoder on synthetic graphs, including an unavailable target profile. It exercises calibration, directed retrieval and the fallback when the partner has no history in the requested role. The weights are synthetic. This checks the computation, not predictive performance.

## Paper experiments

See the [data and reproduction guide](docs/experiments.md) for the training and evaluation commands, external datasets, split manifests and archived checkpoints required for the paper results. The synthetic example runs independently.

```bash
python -m sparc_ddi --help
python -m sparc_ddi train --help
python -m sparc_ddi evaluate --help
```

## Attribution

The backbone builds on [HDN-DDI by Jinchen Sun and Haoran Zheng](https://doi.org/10.1186/s12859-025-06052-0). The original [MIT license](LICENSE) is retained. The single-drug cold-start setup follows [SA-DDI](https://pmc.ncbi.nlm.nih.gov/articles/PMC9337739/).
