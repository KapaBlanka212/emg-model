from torch import nn


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(width, width, 7, padding=3 * dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Conv1d(width, width, 7, padding=3 * dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
        )

    def forward(self, features):
        return (features + self.layers(features)).relu()


class EMGNet(nn.Module):
    def __init__(self, channels=8, classes=18, width=64, attention=False):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(channels, width, 15, padding=7, stride=2, bias=False),
            nn.BatchNorm1d(width), nn.ReLU(), nn.AvgPool1d(4),
        )
        self.temporal = nn.Sequential(*(TemporalBlock(width, d) for d in (1, 2, 4)))
        self.attention = nn.Conv1d(width, 1, 1) if attention else None
        self.feat_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(width, classes)

    def embed(self, signals):
        x = self.temporal(self.stem(signals))
        pooled = x.mean(-1) if self.attention is None else (x * self.attention(x).softmax(-1)).sum(-1)
        return self.feat_norm(pooled)

    def forward(self, signals):
        return self.head(self.dropout(self.embed(signals)))
