from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GENConv, GINEConv, global_max_pool, global_mean_pool


def make_mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.BatchNorm1d(hidden_dim),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


class AtomFieldEncoder(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.embeddings = nn.ModuleDict(
            {
                "atomic_num": nn.Embedding(119, hidden_dim),
                "chirality": nn.Embedding(4, hidden_dim),
                "degree": nn.Embedding(7, hidden_dim),
                "formal_charge": nn.Embedding(6, hidden_dim),
                "hcount": nn.Embedding(6, hidden_dim),
                "hybridization": nn.Embedding(6, hidden_dim),
                "aromatic": nn.Embedding(2, hidden_dim),
                "ring": nn.Embedding(2, hidden_dim),
            }
        )
        self.mass_proj = nn.Linear(1, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph) -> torch.Tensor:
        feat = sum(self.embeddings[key](graph[key]) for key in self.embeddings)
        feat = feat + self.mass_proj(graph["mass"].unsqueeze(-1))
        return self.dropout(self.norm(feat))


class EdgeFieldEncoder(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.embeddings = nn.ModuleDict(
            {
                "bond_type": nn.Embedding(5, hidden_dim),
                "bond_stereo": nn.Embedding(7, hidden_dim),
                "bond_dir": nn.Embedding(6, hidden_dim),
                "bond_conjugated": nn.Embedding(2, hidden_dim),
                "bond_ring": nn.Embedding(2, hidden_dim),
            }
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph) -> torch.Tensor:
        feat = sum(self.embeddings[key](graph[key]) for key in self.embeddings)
        return self.dropout(self.norm(feat))


class GINBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.conv = GINEConv(make_mlp(hidden_dim, hidden_dim, hidden_dim, dropout), edge_dim=hidden_dim)
        self.norm = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        h = self.conv(x, edge_index, edge_attr)
        h = self.norm(h)
        h = F.relu(h)
        h = self.dropout(h)
        return h + x


class DenseGraphBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.conv = GENConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            aggr="softmax",
            edge_dim=hidden_dim,
            msg_norm=True,
            learn_msg_scale=True,
        )
        self.norm = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        h = self.conv(x, edge_index, edge_attr)
        h = self.norm(h)
        h = F.relu(h)
        h = self.dropout(h)
        return h + x


class MolecularGNNEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_layers: int = 4, dropout: float = 0.2, backbone: str = "dgcn"):
        super().__init__()
        backbone = backbone.lower().strip()
        if backbone not in {"gin", "dgcn"}:
            raise ValueError(f"Unsupported GNN backbone: {backbone}")
        self.atom_encoder = AtomFieldEncoder(hidden_dim, dropout)
        self.edge_encoder = EdgeFieldEncoder(hidden_dim, dropout)
        block_cls = GINBlock if backbone == "gin" else DenseGraphBlock
        self.blocks = nn.ModuleList([block_cls(hidden_dim, dropout) for _ in range(num_layers)])
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.feature_dim = hidden_dim

    def forward(self, graph) -> torch.Tensor:
        x = self.atom_encoder(graph)
        edge_attr = self.edge_encoder(graph)
        for block in self.blocks:
            x = block(x, graph.edge_index, edge_attr)
        pooled = torch.cat([global_mean_pool(x, graph.batch), global_max_pool(x, graph.batch)], dim=1)
        return self.readout(pooled)

