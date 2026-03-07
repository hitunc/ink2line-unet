"""
Combined Loss: BCE + Dice + clDice
For ink-to-clean-line segmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_skeletonize(x, iters=3):
    """
    Differentiable skeletonization using iterative min-max pooling.
    Approximates morphological thinning in a GPU-friendly way.
    """
    for _ in range(iters):
        min_pool = -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)
        max_min = F.max_pool2d(min_pool, kernel_size=3, stride=1, padding=1)
        x = F.relu(x - max_min)
    return x


def soft_dice(pred, target, smooth=1.0):
    """Standard soft Dice coefficient."""
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    return ((2.0 * intersection + smooth) /
            (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + smooth)).mean()


def soft_cldice(pred, target, skel_iters=3, smooth=1.0):
    """
    Soft clDice: centerline Dice for topological correctness.
    Measures how well the predicted skeleton aligns with the target volume
    and vice versa.
    """
    skel_pred = soft_skeletonize(pred, iters=skel_iters)
    skel_target = soft_skeletonize(target, iters=skel_iters)

    # Topology precision: skeleton of prediction inside target volume
    tprec_num = (skel_pred * target).sum()
    tprec_den = skel_pred.sum() + smooth

    # Topology sensitivity: skeleton of target inside prediction volume
    tsens_num = (skel_target * pred).sum()
    tsens_den = skel_target.sum() + smooth

    tprec = (tprec_num + smooth) / tprec_den
    tsens = (tsens_num + smooth) / tsens_den

    cldice = 2.0 * (tprec * tsens) / (tprec + tsens + smooth)
    return cldice


class CombinedLoss(nn.Module):
    """
    Combined loss: BCE + Dice + clDice

    loss = w_bce * BCE + w_dice * (1 - Dice) + w_cldice * (1 - clDice)
    """

    def __init__(self, w_bce=1.0, w_dice=1.0, w_cldice=0.5, skel_iters=3):
        super().__init__()
        self.w_bce = w_bce
        self.w_dice = w_dice
        self.w_cldice = w_cldice
        self.skel_iters = skel_iters
        self.bce = nn.BCELoss()

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = 1.0 - soft_dice(pred, target)
        cldice_loss = 1.0 - soft_cldice(pred, target, skel_iters=self.skel_iters)

        total = (self.w_bce * bce_loss +
                 self.w_dice * dice_loss +
                 self.w_cldice * cldice_loss)
        return total
