"""Independent RGB/Depth MobileNetV2 encoders with deep Add or SE-Add fusion.

The standalone constructor supports both fusion modes for model-level checks.
"""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .fusion import SEFusion


def convert_to_depth_stem(backbone):
    """Adapt an independent RGB MobileNetV2 stem to one depth channel in place.

    Preserve the local convolution geometry (including padding=0) and initialize
    the depth kernel by averaging the original three input-channel kernels.
    """
    old = backbone.low_level_features[0][0]
    if not isinstance(old, nn.Conv2d) or old.in_channels != 3 or old.groups != 1:
        raise ValueError('Depth adaptation requires a three-channel ordinary RGB stem')
    new = nn.Conv2d(
        in_channels=1, out_channels=old.out_channels,
        kernel_size=old.kernel_size, stride=old.stride, padding=old.padding,
        dilation=old.dilation, groups=old.groups, bias=old.bias is not None,
        padding_mode=old.padding_mode,
    ).to(device=old.weight.device, dtype=old.weight.dtype)
    with torch.no_grad():
        new.weight.copy_(old.weight.mean(dim=1, keepdim=True))
        if old.bias is not None:
            new.bias.copy_(old.bias)
    new.train(old.training)
    backbone.low_level_features[0][0] = new
    return backbone


class DualBranchDeepLabV3Plus(nn.Module):
    """Two independent encoders, deep feature fusion, RGB skip, one head.

    RGB and Depth share an initial weight source, but never parameter objects,
    BatchNorm modules or running-statistic storage. Input is [R_n,G_n,B_n,D_n].
    """

    def __init__(self, rgb_backbone, classifier, *, fusion_type='add', se_reduction=16):
        super().__init__()
        if fusion_type not in ('add', 'se_add'):
            raise ValueError('Expected fusion_type to be add or se_add')

        self.rgb_backbone = rgb_backbone
        self.depth_backbone = convert_to_depth_stem(deepcopy(rgb_backbone))
        self.classifier = classifier
        self.fusion_type = fusion_type
        self.fusion_level = 'high'
        self.high_fusion = None
        if fusion_type == 'se_add':
            stem_weight = rgb_backbone.low_level_features[0][0].weight
            self.high_fusion = SEFusion(channels=320, reduction=se_reduction).to(stem_weight)

    def forward_features(self, x):
        """Expose the exact feature dictionary passed to the existing head."""
        if x.ndim != 4 or x.shape[1] != 4:
            raise ValueError('Dual-branch input must have shape [B,4,H,W]')
        rgb = self.rgb_backbone(x[:, :3])
        depth = self.depth_backbone(x[:, 3:4])
        for key, channels in (('low_level', 24), ('out', 320)):
            if key not in rgb or key not in depth:
                raise ValueError('Both MobileNetV2 branches must return %s' % key)
            if rgb[key].shape != depth[key].shape:
                raise ValueError('%s RGB/Depth feature shapes differ: %s / %s' %
                                 (key, tuple(rgb[key].shape), tuple(depth[key].shape)))
            if rgb[key].ndim != 4 or rgb[key].shape[1] != channels:
                raise ValueError('%s requires %d-channel BCHW MobileNetV2 features' % (key, channels))
        # Only deep features are fused. Depth low-level features feed its own encoder.
        if self.high_fusion is None:
            fused_high = rgb['out'] + depth['out']
        else:
            fused_high = self.high_fusion(rgb['out'], depth['out'])
        return {'low_level': rgb['low_level'], 'out': fused_high}

    def forward(self, x):
        features = self.forward_features(x)
        logits = self.classifier(features)
        return F.interpolate(logits, size=x.shape[-2:], mode='bilinear', align_corners=False)


def deeplabv3plus_dual_mobilenet(num_classes=2, output_stride=16, pretrained_backbone=True,
                               *, fusion_type='add', se_reduction=16):
    """Build a standalone dual model with Add or SE-Add fusion.

    Build the project's original three-channel segmentation backbone first,
    then make its independent Depth copy. The original ASPP and decoder are reused.
    """
    from .modeling import deeplabv3plus_mobilenet

    rgb_model = deeplabv3plus_mobilenet(
        num_classes=num_classes, output_stride=output_stride,
        pretrained_backbone=pretrained_backbone,
    )
    return DualBranchDeepLabV3Plus(rgb_model.backbone, rgb_model.classifier,
                                  fusion_type=fusion_type, se_reduction=se_reduction)
