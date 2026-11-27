"""Standard Squeeze-and-Excitation channel attention."""

from torch import nn


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        if (not isinstance(channels, int) or not isinstance(reduction, int)
                or channels <= 0 or reduction <= 0):
            raise ValueError('SE channels and reduction must be positive integers')

        self.channels = channels
        hidden_channels = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, channels, bias=False),
            nn.Sigmoid(),
        )

    def get_weights(self, x):
        """Return per-sample channel weights with shape [B,C,1,1]."""
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError('SE requires a BCHW tensor with %d channels' % self.channels)
        pooled = self.avg_pool(x).flatten(1)
        return self.fc(pooled).reshape(x.shape[0], self.channels, 1, 1)

    def forward(self, x):
        return x * self.get_weights(x)
