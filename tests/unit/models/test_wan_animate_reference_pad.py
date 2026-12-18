"""Wan Animate's reference: official padding_resize (Wan2.2 wan/animate.py) scales the whole reference
to fit the generation size with cv2 INTER_LINEAR and centres it on black."""

import cv2
import numpy as np
import pytest
import torch

from bcvideonodes.models.common.animate import AnimateAdapter
from bcvideonodes.models.wan_animate.adapter import WanAnimateAdapter, padding_resize


def official_padding_resize(img_ori, height, width):
    """wan/animate.py padding_resize, black padding, INTER_LINEAR."""
    ori_height, ori_width, channel = img_ori.shape
    img_pad = np.zeros((height, width, channel))
    if (ori_height / ori_width) > (height / width):
        new_width = int(height / ori_height * ori_width)
        img = cv2.resize(img_ori, (new_width, height), interpolation=cv2.INTER_LINEAR)
        padding = int((width - new_width) / 2)
        img_pad[:, padding: padding + new_width, :] = img
    else:
        new_height = int(width / ori_width * ori_height)
        img = cv2.resize(img_ori, (width, new_height), interpolation=cv2.INTER_LINEAR)
        padding = int((height - new_height) / 2)
        img_pad[padding: padding + new_height, :, :] = img
    return np.uint8(img_pad)


@pytest.mark.parametrize("rows, cols, width, height", [(1920, 1280, 720, 1280), (1000, 500, 832, 480), (1280, 720, 720, 1280)])
def test_padding_resize_matches_official(rows, cols, width, height):
    rng = np.random.default_rng(0)
    src = rng.integers(0, 256, (rows, cols, 3), dtype=np.uint8)
    image = torch.from_numpy(src).float().div(255).unsqueeze(0)
    out = padding_resize(image, width, height)
    assert tuple(out.shape) == (1, height, width, 3)
    ours = (out[0] * 255).round().to(torch.uint8).numpy()
    assert np.array_equal(ours, official_padding_resize(src, height, width))


def test_only_wan_animate_pads_the_reference():
    image = torch.rand(1, 1920, 1280, 3)
    assert WanAnimateAdapter("n", "full").reference(image, 720, 1280).shape[1:3] == (1280, 720)
    assert AnimateAdapter("n", "full").reference(image, 720, 1280) is image
