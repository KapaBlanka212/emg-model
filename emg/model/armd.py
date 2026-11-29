import torch
from torch import nn


class MovingForecastHead(nn.Module):
    def __init__(self, hidden, channels, bins, bin_size):
        super().__init__()
        self.channels, self.bins, self.bin_size = channels, bins, bin_size
        self.predict = nn.Linear(hidden + 1, channels * bins)

    def loss(self, model, signals):
        batch, channels, _ = signals.shape
        step = torch.randint(1, self.bins + 1, (batch,), device=signals.device)
        span = self.bins * self.bin_size
        start = (self.bins - step) * self.bin_size
        offsets = start[:, None] + torch.arange(span, device=signals.device)
        shifted = signals.gather(-1, offsets[:, None].expand(-1, channels, -1))
        goal = signals[..., span:]
        current = self.envelope(shifted)
        future = self.envelope(goal)

        # alpha(t) decreases with the shift. The past-only state has the smallest alpha.
        progress = step.to(signals.dtype).reshape(-1, 1) / self.bins
        alpha = torch.cos(progress * torch.pi / 2).square().clamp_min(0.01)
        encoded = torch.cat([model.encode(shifted), progress], dim=1)
        estimate = self.predict(encoded).reshape_as(current)
        alpha = alpha[:, :, None]
        predicted_future = alpha * current + (1 - alpha) * estimate
        target_trend = (current - alpha.sqrt() * future) / (1 - alpha).sqrt()
        predicted_trend = (current - alpha.sqrt() * predicted_future) / (1 - alpha).sqrt()
        return nn.functional.l1_loss(predicted_trend, target_trend)

    def envelope(self, x):
        return x.reshape(-1, self.channels, self.bins, self.bin_size).square().mean(-1).clamp_min(1e-8).sqrt().log1p()
