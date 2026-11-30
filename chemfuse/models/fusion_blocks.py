from __future__ import annotations

import torch
import torch.nn as nn


class VectorProjector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.feature_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualConv1DBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class ResidualCNNVectorProjector(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float,
        conv_channels: int = 64,
        conv_layers: int = 2,
        kernel_size: int = 5,
    ):
        super().__init__()
        self.global_branch = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.local_stem = nn.Sequential(
            nn.Conv1d(1, conv_channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
        )
        self.local_blocks = nn.Sequential(
            *[ResidualConv1DBlock(conv_channels, kernel_size=kernel_size, dropout=dropout) for _ in range(conv_layers)]
        )
        self.local_proj = nn.Sequential(
            nn.Linear(conv_channels * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.merge = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.feature_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global_feat = self.global_branch(x)
        local = self.local_stem(x.unsqueeze(1))
        local = self.local_blocks(local)
        avg_pool = torch.mean(local, dim=-1)
        max_pool = torch.amax(local, dim=-1)
        local_feat = self.local_proj(torch.cat([avg_pool, max_pool], dim=1))
        return self.merge(torch.cat([global_feat, local_feat], dim=1))


class FeatureFusion(nn.Module):
    def __init__(self, feature_dims: list[int], hidden_dim: int, mode: str = "gated", num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.mode = mode.lower().strip()
        self.num_modalities = len(feature_dims)
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for dim in feature_dims
            ]
        )
        if self.mode == "concat":
            self.fuser = nn.Sequential(
                nn.Linear(hidden_dim * self.num_modalities, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif self.mode == "gated":
            self.gate = nn.Sequential(
                nn.Linear(hidden_dim, max(hidden_dim // 2, 1)),
                nn.GELU(),
                nn.Linear(max(hidden_dim // 2, 1), 1),
            )
            self.fuser = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif self.mode in {"attn", "self_attn", "crossattn", "cross_attn"}:
            if hidden_dim % num_heads != 0:
                raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
            if self.mode in {"attn", "self_attn"}:
                self.attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, batch_first=True, dropout=dropout)
            else:
                self.query = nn.Parameter(torch.zeros(1, 1, hidden_dim))
                nn.init.normal_(self.query, std=0.02)
                self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, batch_first=True, dropout=dropout)
            self.norm = nn.LayerNorm(hidden_dim)
            self.fuser = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        else:
            raise ValueError(f"Unsupported fusion mode: {mode}")

    def forward(self, features: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        tokens = torch.stack([proj(feat) for proj, feat in zip(self.projections, features)], dim=1)
        weights = None
        if self.mode == "concat":
            fused = self.fuser(tokens.flatten(1))
        elif self.mode == "gated":
            weights = torch.softmax(self.gate(tokens).squeeze(-1), dim=1)
            fused = self.fuser((tokens * weights.unsqueeze(-1)).sum(dim=1))
        elif self.mode in {"attn", "self_attn"}:
            attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
            fused = self.fuser(self.norm(tokens + attn_out).mean(dim=1))
        else:
            query = self.query.expand(tokens.size(0), -1, -1)
            attn_out, _ = self.cross_attn(query, tokens, tokens, need_weights=False)
            fused = self.fuser(self.norm(attn_out[:, 0]))
        return fused, weights
