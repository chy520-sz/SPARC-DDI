import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops, remove_self_loops


def offsets(counts):
    return np.cumsum(counts) - counts


def segments(counts):
    owners = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    within = np.arange(len(owners), dtype=np.int64) - offsets(counts)[owners]
    return owners, within


class CollateDrugPairs:
    """Gather complete molecular and bipartite batches from contiguous CPU arrays."""

    def __init__(self, graphs, substructures):
        self.drug_indices = {drug: i for i, drug in enumerate(graphs)}
        self.features = np.concatenate([graph.x.numpy() for graph in graphs.values()])
        self.node_count = np.array([graph.num_nodes for graph in graphs.values()], dtype=np.int64)
        self.node_offset = offsets(self.node_count)
        self.molecule_nodes = np.array(
            [int(graph.y.eq(2).nonzero()[0, 0]) for graph in graphs.values()],
            dtype=np.int64,
        )
        self.node_types = np.concatenate([graph.y.numpy() for graph in graphs.values()])

        edges = []
        for graph in graphs.values():
            edge_index, _ = remove_self_loops(graph.edge_index)
            edge_index, _ = add_self_loops(edge_index, num_nodes=graph.num_nodes)
            edges.append(edge_index.numpy())
        self.edges = np.concatenate(edges, axis=1)
        self.edge_count = np.array([edge.shape[1] for edge in edges], dtype=np.int64)
        self.edge_offset = offsets(self.edge_count)

        fragments = [substructures[drug] for drug in graphs]
        self.fragments = np.concatenate(fragments, dtype=np.int64)
        self.fragment_count = np.array(list(map(len, fragments)), dtype=np.int64)
        self.fragment_offset = offsets(self.fragment_count)

    def molecule_batch(self, indices):
        node_counts = self.node_count[indices]
        starts = offsets(node_counts)
        batch, local_node = segments(node_counts)
        nodes = self.node_offset[indices][batch] + local_node
        edge_batch, local_edge = segments(self.edge_count[indices])
        edges = self.edge_offset[indices][edge_batch] + local_edge
        return Data(
            x=torch.from_numpy(self.features[nodes]),
            y=torch.from_numpy(self.node_types[nodes]),
            edge_index=torch.from_numpy(self.edges[:, edges] + starts[edge_batch]),
            batch=torch.from_numpy(batch),
            graph_count=len(indices),
            molecular_nodes=torch.from_numpy(starts + self.molecule_nodes[indices]),
            self_loops_included=True,
        ), starts

    def __call__(self, rows):
        heads, tails, labels = np.asarray(
            [
                (self.drug_indices[head], self.drug_indices[tail], label)
                for head, tail, label in rows
            ],
            dtype=np.int64,
        ).T
        return (*self.indexed(heads, tails), torch.from_numpy(labels.copy()))

    def indexed(self, heads, tails):
        """Batch aligned integer drug indices without resolving names or labels."""
        head, head_starts = self.molecule_batch(heads)
        tail, tail_starts = self.molecule_batch(tails)
        head_count = self.fragment_count[heads]
        pairs, local_edge = segments(head_count * self.fragment_count[tails])
        head_positions = self.fragment_offset[heads][pairs] + local_edge % head_count[pairs]
        tail_positions = self.fragment_offset[tails][pairs] + local_edge // head_count[pairs]
        cross = np.stack(
            (
                head_starts[pairs] + self.fragments[head_positions],
                tail_starts[pairs] + self.fragments[tail_positions],
            )
        )
        return head, tail, Data(edge_index=torch.from_numpy(cross))
