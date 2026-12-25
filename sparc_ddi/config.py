"""Dimensions and defaults for the paper model."""

CLASSES = 86
K = 5
MODEL_ARGS = dict(
    in_features=66,
    hidd_dim=128,
    kge_dim=128,
    rel_total=CLASSES,
    heads_out_feat_params=[64] * 6,
    blocks_params=[2] * 6,
    inter_self_loops=False,
    reuse_self_loops=True,
)
SHALLOW = 2
WIDTH = 128
DROP = 0.30
BIO_ALIGN = 0.05
GATE_LIMIT = 0.35
