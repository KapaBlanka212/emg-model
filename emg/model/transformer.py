import torch
from torch import nn

TRANSFORMER_OPTIONS = {'patch_size': 20, 'heads': 4, 'dropout': 0.2}


class EMGPatchTransformer(nn.Module):
    def __init__(self, channels, classes, width=96, window=400, patch_size=20,
                 heads=4, layers=3, dropout=0.2, ffn_mult=4):
        super().__init__()
        if width % heads:
            raise ValueError('Ширина модели должна делиться на число голов')
        self.window, self.patch_size = window, patch_size
        tokens = window // patch_size
        self.stem = nn.Sequential(
            nn.Conv1d(channels, width, 15, padding=7, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.AvgPool1d(patch_size),
        )
        self.energy = nn.Linear(channels, width)
        self.position = nn.Parameter(torch.randn(1, tokens, width) * 0.1)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=ffn_mult * width, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.output_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(width, classes)

    def embed(self, signals):
        if signals.size(-1) != self.window:
            raise ValueError(f'Ожидается окно из {self.window} отсчётов')
        p = self.patch_size
        patches = signals[..., : (self.window // p) * p].unfold(-1, p, p)       # [B, C, T, p]
        log_energy = patches.square().mean(-1).clamp_min(1e-6).log()             # [B, C, T]
        x = self.stem(signals).transpose(1, 2) + self.energy(log_energy.transpose(1, 2))
        x = self.encoder(x + self.position)
        return self.output_norm(x).mean(dim=1)

    def forward(self, signals):
        return self.head(self.dropout(self.embed(signals)))
