"""
Loss functions for segmentation training.
"""
import torch
import torch.nn as nn


def dice_loss(pred, target, eps=1e-6):
    """
    Dice loss for segmentation.
    
    Args:
        pred: Model predictions (logits)
        target: Ground truth masks
        eps: Small epsilon to avoid division by zero
    
    Returns:
        Dice loss value
    """
    pred = torch.sigmoid(pred)  # Apply sigmoid to logits
    pred = pred.view(pred.size(0), -1)
    target = target.view(target.size(0), -1)
    inter = (pred * target).sum(1)
    union = pred.sum(1) + target.sum(1)
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice.mean()


def combined_loss(pred, target, bce_weight=0.5, dice_weight=0.5):
    """
    Combined BCE and Dice loss.
    
    Args:
        pred: Model predictions (logits)
        target: Ground truth masks
        bce_weight: Weight for BCE loss
        dice_weight: Weight for Dice loss
    
    Returns:
        Combined loss value
    """
    bce = nn.BCEWithLogitsLoss()(pred, target)
    dice = dice_loss(pred, target)
    return bce_weight * bce + dice_weight * dice
