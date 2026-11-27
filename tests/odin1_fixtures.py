"""Synthetic RGB, depth, and binary labels for disk-backed ODIN1 tests."""

from pathlib import Path

import numpy as np
from PIL import Image


SPLIT_COUNTS = (('training', 4), ('validation', 2), ('testing', 1))


def write_odin1(root, source_size_hw, split_counts=SPLIT_COUNTS, *, include_depth=True):
    root = Path(root)
    height, width = source_size_hw
    labels = np.zeros((height, width), dtype=np.uint8)
    labels[:, width // 2:] = 255
    depth = np.full((height, width), 256, dtype=np.uint16)
    depth[:, width // 2:] = 768
    depth[:height // 2] = 0
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[..., 0] = labels
    rgb[..., 1] = 128
    label_image = Image.fromarray(labels)
    depth_image = Image.fromarray(depth)
    for split, count in split_counts:
        split_root = root / split
        for category in ('image_data', 'gt_image'):
            (split_root / category).mkdir(parents=True, exist_ok=True)
        if include_depth:
            (split_root / 'dense_depth').mkdir(parents=True, exist_ok=True)
        for sample in range(count):
            filename = f'{split}_{sample}.png'
            rgb[..., 2] = 32 * sample % 256
            Image.fromarray(rgb).save(split_root / 'image_data' / filename)
            label_image.save(split_root / 'gt_image' / filename)
            if include_depth:
                depth_image.save(split_root / 'dense_depth' / filename)
    return root
