"""Build Intrinsic's backbones without torch.hub.

The published stage weights replace these parameters. The original code still
calls torch.hub.load, which asks GitHub whether the repo is a fork and then
downloads an ImageNet checkpoint we never use. That request fails when the
API rate limit is exhausted, before any image is decomposed.
"""

from __future__ import annotations

import torch


def install() -> None:
    import altered_midas.blocks as blocks

    blocks._make_pretrained_resnext101_wsl = _resnext
    blocks._make_pretrained_efficientnet_lite3 = _efficientnet_lite3


def _resnext(use_pretrained, in_chan=3, group_width=8, aa=False):
    import altered_midas.blocks as blocks

    if aa:
        import antialiased_cnns

        if group_width != 8:
            print("group_width must be 8 when using antialiased resnext101_32x8d_wsl, ignoring group_width")
        resnet = antialiased_cnns.resnext101_32x8d_wsl(pretrained=False)
    else:
        from torchvision.models import resnext101_32x8d

        if group_width != 8:
            raise ValueError(f"unsupported ResNeXt group width {group_width}")
        resnet = resnext101_32x8d(weights=None)

    if in_chan != 3:
        resnet.conv1 = torch.nn.Conv2d(in_chan, 64, 7, 2, 3, bias=False)
    return blocks._make_resnet_backbone(resnet)


def _efficientnet_lite3(use_pretrained, exportable=False, in_chan=3):
    import altered_midas.blocks as blocks
    import geffnet

    efficientnet = geffnet.tf_efficientnet_lite3(pretrained=False)
    if in_chan != 3:
        efficientnet.conv_stem = blocks.Conv2dSame(
            in_chan, 32, kernel_size=(3, 3), stride=(2, 2), bias=False
        )
    return blocks._make_efficientnet_backbone(efficientnet)
