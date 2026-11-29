import numpy as np
import torch
from torch import nn

TEMGNET_OPTIONS = {"heads": 8, "ff_dim": 256, "dropout": 0.1, "mu": 255.0}


class TEMGNet4(nn.Module):
    """Model 4: square patches across all electrodes, CLS, one pre-norm attention block."""
    def __init__(self, channels, classes, width, window, heads, ff_dim, dropout, mu):
        super().__init__()
        if width % heads or window < channels or mu <= 0:
            raise ValueError("Некорректная конфигурация TEMGNet")
        self.window, self.mu = window, mu
        # Linear projection of flattened [S,S] patches, shared across time.
        self.patch = nn.Conv1d(channels, width, kernel_size=channels, stride=channels)
        self.cls = nn.Parameter(torch.empty(1, 1, width))
        self.position = nn.Parameter(torch.empty(1, 1 + window // channels, width))
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            width, heads, ff_dim,
            dropout=dropout,
            activation="gelu",
            norm_first=True,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=3,
            enable_nested_tensor=False,
        )
        self.output_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, classes)

    def embed(self, x):
        if x.size(-1) != self.window:
            raise ValueError("Размер окна отличается от обучающего")
        return self.encode(x)

    def encode(self, x):
        x = x.sign() * torch.log1p(self.mu * x.abs()) / np.log1p(self.mu).item()
        tokens = self.patch(x).transpose(1, 2)
        tokens = torch.cat((self.cls.expand(tokens.size(0), -1, -1), tokens), dim=1)
        cls = self.encoder(tokens + self.position[:, :tokens.size(1)])[:, 0]
        return self.output_norm(cls)

    def forward(self, x):
        return self.head(self.embed(x))
