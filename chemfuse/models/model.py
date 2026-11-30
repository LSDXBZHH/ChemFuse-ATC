from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .fusion_blocks import FeatureFusion, ResidualCNNVectorProjector, VectorProjector
from .gnn_encoder import MolecularGNNEncoder


class CachedGNNFusionATC(nn.Module):
    def __init__(
        self,
        modalities: Sequence[str],
        vector_input_dims: dict[str, int],
        level_dims: dict[str, int],
        encoder_hidden_dim: int = 512,
        modality_dim: int = 256,
        fusion_hidden_dim: int = 512,
        fusion_mode: str = "gated",
        fusion_heads: int = 4,
        dropout: float = 0.3,
        vector_encoder: str = "rescnn",
        conv_channels: int = 64,
        conv_layers: int = 2,
        conv_kernel_size: int = 5,
        gnn_hidden_dim: int = 256,
        gnn_num_layers: int = 4,
        gnn_dropout: float = 0.2,
        gnn_backbone: str = "dgcn",
    ):
        super().__init__()
        self.modalities = list(modalities)
        self.levels = list(level_dims.keys())
        self.level_dims = dict(level_dims)
        self.vector_projectors = nn.ModuleDict()
        feature_dims = []
        for modality in self.modalities:
            if modality in {"image", "molformer", "morgan"}:
                if vector_encoder.lower().strip() == "mlp":
                    self.vector_projectors[modality] = VectorProjector(
                        input_dim=int(vector_input_dims[modality]),
                        hidden_dim=encoder_hidden_dim,
                        out_dim=modality_dim,
                        dropout=dropout,
                    )
                elif vector_encoder.lower().strip() in {"rescnn", "cnn", "residual_cnn"}:
                    self.vector_projectors[modality] = ResidualCNNVectorProjector(
                        input_dim=int(vector_input_dims[modality]),
                        hidden_dim=encoder_hidden_dim,
                        out_dim=modality_dim,
                        dropout=dropout,
                        conv_channels=conv_channels,
                        conv_layers=conv_layers,
                        kernel_size=conv_kernel_size,
                    )
                else:
                    raise ValueError(f"Unsupported vector_encoder: {vector_encoder}")
                feature_dims.append(modality_dim)
            elif modality == "gnn":
                self.gnn = MolecularGNNEncoder(
                    hidden_dim=gnn_hidden_dim,
                    num_layers=gnn_num_layers,
                    dropout=gnn_dropout,
                    backbone=gnn_backbone,
                )
                feature_dims.append(self.gnn.feature_dim)
            else:
                raise ValueError(f"Unsupported modality: {modality}")
        self.fusion = FeatureFusion(feature_dims, hidden_dim=fusion_hidden_dim, mode=fusion_mode, num_heads=fusion_heads, dropout=dropout)
        self.heads = nn.ModuleDict({level: nn.Linear(fusion_hidden_dim, dim) for level, dim in self.level_dims.items()})

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        features = []
        for modality in self.modalities:
            if modality in self.vector_projectors:
                features.append(self.vector_projectors[modality](batch[modality]))
            elif modality == "gnn":
                features.append(self.gnn(batch["graph"]))
        fused, gate_weights = self.fusion(features)
        outputs = {level: self.heads[level](fused) for level in self.levels}
        if gate_weights is not None:
            outputs["_gate_weights"] = gate_weights
        return outputs


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
