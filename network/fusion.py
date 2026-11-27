"""Independent RGB/Depth SE reweighting followed by elementwise addition."""

from torch import nn

from .attention import SEBlock


class SEFusion(nn.Module):
    def __init__(self, channels=320, reduction=16):
        super().__init__()
        self.se_rgb = SEBlock(channels, reduction)
        self.se_depth = SEBlock(channels, reduction)

    def forward(self, rgb_feat, depth_feat):
        if rgb_feat.shape != depth_feat.shape:
            raise ValueError('SE-Add requires identical RGB/Depth feature shapes: %s / %s' %
                             (tuple(rgb_feat.shape), tuple(depth_feat.shape)))
        return self.se_rgb(rgb_feat) + self.se_depth(depth_feat)
