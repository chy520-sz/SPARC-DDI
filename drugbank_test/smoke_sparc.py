"""Run SPARC-DDI on synthetic graphs without a dataset or checkpoint."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs
from torch_geometric.data import Data

from pair_batch import CollateDrugPairs
from run_v2_race_b_v3 import AnchorHDN
from run_v2_stage5d_summary import known_partner_counts
from run_v2_stage6_unified_ours import directed_votes, role_probability
from run_v2_stage7_plan_b_hardening import sigmoid_fuse


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    drugs = ["known", "partner", "cold"]
    graphs = {
        name: Data(x=torch.randn(3, 66), y=torch.tensor([0, 1, 2]),
                   edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]))
        for name in drugs
    }
    collate = CollateDrugPairs(graphs, {name: [1] for name in drugs})
    assets = SimpleNamespace(morgan=torch.rand(3, 2048), true_target=torch.rand(3, 128),
                             usable_target=torch.tensor([True, True, False]))
    model = AnchorHDN("b12", assets).eval()
    model.bio_gate.fill_(0.1)  # Exercise the adapter before training.
    train = pd.DataFrame([("known", "partner", 2)], columns=["ID1", "ID2", "Y"])
    query = pd.DataFrame([("cold", "partner"), ("partner", "cold")],
                         columns=["ID1", "ID2"], index=[1, 2])
    heads = query.ID1.map(collate.drug_indices).to_numpy(copy=True)
    tails = query.ID2.map(collate.drug_indices).to_numpy(copy=True)
    head, tail, cross = collate.indexed(heads, tails)
    head.drug_index = torch.from_numpy(heads)
    tail.drug_index = torch.from_numpy(tails)
    scores = model.KGE.score_all(*model.encode(head, tail, cross))
    base = scores.softmax(1).numpy()
    counts = known_partner_counts(train, query)
    calibrated = role_probability(base, counts, (1.0, 0.1, 0.5))
    fingerprints = {name: DataStructs.CreateFromBitString(bits)
                    for name, bits in zip(drugs, ("1100", "0011", "1110"))}
    votes, active, similarity = directed_votes(train, query, fingerprints)
    result, weights = sigmoid_fuse(calibrated, votes, active, similarity, (0.3, 0.9, 0.45, 10))
    assert result.shape == (2, 86) and np.isfinite(result).all()
    np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-6)
    assert weights[0] > 0 and votes[0, 2] == 1
    assert weights[1] == 0
    np.testing.assert_allclose(result[1], base[1])
    print("Passed: 86-class forward pass, role prior, directed retrieval and no-match fallback.")


if __name__ == "__main__":
    main()
