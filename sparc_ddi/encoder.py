"""MMCA: cross-modal alignment at the six virtual-node readouts."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.utils import scatter
from torch_geometric.utils import softmax as segment_softmax

from .backbone import HDN_DDI, molecular_readout, normalize_graph
from .config import DROP, GATE_LIMIT, MODEL_ARGS, SHALLOW, WIDTH


class AnchorHDN(HDN_DDI):
    """Original message-passing blocks, with additive virtual readout adapters."""

    def __init__(self, arm, assets):
        super().__init__(**MODEL_ARGS)
        self.arm = arm
        self.register_buffer("morgan", assets.morgan, persistent=False)
        self.chem = nn.Sequential(
            nn.Linear(2048, 64),
            nn.GELU(),
            nn.Dropout(DROP),
            nn.Linear(64, WIDTH),
            nn.LayerNorm(WIDTH),
        )
        if arm == "b11":
            self.brics_scores = nn.ModuleList(
                nn.Linear(WIDTH, 1, bias=False) for _ in range(SHALLOW)
            )
            self.chem_gate = nn.Parameter(torch.zeros(SHALLOW))
            self.brics_gate = nn.Parameter(torch.zeros(SHALLOW))
        else:
            self.register_buffer("target", assets.true_target, persistent=False)
            self.register_buffer("target_available", assets.usable_target, persistent=False)
            self.bio_predict = nn.Sequential(
                nn.Linear(2 * WIDTH, WIDTH),
                nn.GELU(),
                nn.Dropout(DROP),
                nn.Linear(WIDTH, WIDTH),
                nn.LayerNorm(WIDTH),
            )
            self.confidence = nn.Linear(2 * WIDTH + 1, 1)
            self.bio_gate = nn.Parameter(torch.zeros(6))

    def read_fragments(self, graph, depth):
        nodes = graph.brics_nodes
        if nodes is None:
            nodes = graph.y.eq(1).nonzero().flatten()
        owners = graph.batch.index_select(0, nodes)
        fragments = graph.x.index_select(0, nodes)
        weights = segment_softmax(
            self.brics_scores[depth](fragments).squeeze(1), owners, num_nodes=graph.graph_count
        )
        out = scatter(
            fragments * weights[:, None], owners, dim=0, dim_size=graph.graph_count, reduce="sum"
        )
        return F.dropout(out, p=DROP, training=self.training)

    def joined_messages(self, h, t, cross):
        n, b = h.num_nodes, h.graph_count
        graph = Data(
            x=torch.cat((h.x, t.x)),
            y=torch.cat((h.y, t.y)),
            batch=torch.cat((h.batch, t.batch + b)),
            graph_count=b * 2,
            edge_index=torch.cat((h.edge_index, t.edge_index + n), dim=1),
            molecular_nodes=torch.cat((h.molecular_nodes, t.molecular_nodes + n)),
            self_loops_included=True,
        )
        if self.arm == "b11":
            graph.brics_nodes = torch.cat((h.brics_nodes, t.brics_nodes + n))
        self._encode_input(graph)
        virtual, fragments = [], []
        for i, block in enumerate(self.blocks):
            x = graph.x
            local = block.intraAtt(graph)
            ih, it = block.interAtt(SimpleNamespace(x=x[:n]), SimpleNamespace(x=x[n:]), cross)
            joined = torch.cat((local, torch.cat((ih, it))), dim=1)
            pooled = F.elu(normalize_graph(block.norm, graph, joined))
            graph.x = block.pool(pooled, graph.edge_index)
            virtual.append(molecular_readout(graph))
            if self.arm == "b11" and i < SHALLOW:
                fragments.append(self.read_fragments(graph, i))
        return virtual, fragments

    def separate_messages(self, h, t, cross):
        self._encode_input(h)
        self._encode_input(t)
        virtual, fragments = [], []
        for i, block in enumerate(self.blocks):
            h, t, hr, tr, *_ = block(h, t, cross)
            virtual.append(torch.cat((hr, tr)))
            if self.arm == "b11" and i < SHALLOW:
                fragments.append(torch.cat((self.read_fragments(h, i), self.read_fragments(t, i))))
        return virtual, fragments

    def readout(self, h, t, cross, *, joined):
        ids = torch.cat((h.drug_index, t.drug_index))
        chem = self.chem(self.morgan[ids])
        virtual, fragments = (
            self.joined_messages(h, t, cross) if joined else self.separate_messages(h, t, cross)
        )
        raw = torch.stack(virtual, dim=1)
        record = raw.new_zeros(3, dtype=torch.float32)
        if self.arm == "b11":
            chem_residual = GATE_LIMIT * self.chem_gate.tanh()[None, :, None] * chem[:, None]
            brics_residual = (
                GATE_LIMIT * self.brics_gate.tanh()[None, :, None] * torch.stack(fragments, dim=1)
            )
            out = torch.cat(
                (raw[:, :SHALLOW] + chem_residual + brics_residual, raw[:, SHALLOW:]), dim=1
            )
        else:
            actual = self.target_available[ids]
            if self.training:
                mask_by_drug = torch.rand(len(self.target_available), device=ids.device) < DROP
                dropped = actual & mask_by_drug[ids]
            else:
                dropped = torch.zeros_like(actual)
            visible = actual & ~dropped
            features = torch.cat((raw, chem[:, None].expand_as(raw)), dim=-1)
            predicted = self.bio_predict(features)
            true = self.target[ids].detach()
            signal = torch.where(visible[:, None, None], true[:, None], predicted)
            confidence = self.confidence(
                torch.cat(
                    (
                        raw,
                        predicted,
                        visible[:, None, None].expand(len(ids), raw.shape[1], 1).to(raw.dtype),
                    ),
                    dim=-1,
                )
            ).sigmoid()
            out = raw + GATE_LIMIT * self.bio_gate.tanh()[None, :, None] * confidence * F.dropout(
                signal, p=DROP, training=self.training
            )
            if self.training:
                cosine = F.cosine_similarity(predicted.float(), true[:, None].float(), dim=-1)
                penalty = ((1 - cosine).mean(1) * actual).sum() / actual.sum().clamp_min(1)
                record = torch.stack((penalty, actual.float().sum(), dropped.float().sum()))
        b = h.graph_count
        return out[:b], out[b:], record

    def encode(self, h, t, cross):
        head, tail, _ = self.readout(h, t, cross, joined=self.training)
        return head, tail, self.co_attention(head, tail)

    def train_scores(self, h, t, cross):
        head, tail, record = self.readout(h, t, cross, joined=True)
        return self.KGE.score_all(head, tail, self.co_attention(head, tail)), record
