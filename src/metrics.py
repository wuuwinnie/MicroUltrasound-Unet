"""
Evaluation metrics for segmentation.
"""
import torch
import numpy as np
from sklearn.metrics import roc_curve, auc
from scipy.spatial.distance import directed_hausdorff


def dice_score(pred, target, eps=1e-6):
    """
    Calculate Dice score.
    
    Args:
        pred: Model predictions (logits)
        target: Ground truth masks
        eps: Small epsilon to avoid division by zero
    
    Returns:
        Dice score
    """
    pred = torch.sigmoid(pred) > 0.5
    pred = pred.cpu().numpy().astype(np.uint8)
    target = target.cpu().numpy().astype(np.uint8)

    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2 * inter + eps) / (union + eps)


def hausdorff_distance(pred, target):
    """
    Calculate Hausdorff distance between prediction and target.
    
    Args:
        pred: Binary prediction mask
        target: Binary ground truth mask
    
    Returns:
        Hausdorff distance or NaN if either mask is empty
    """
    pred_pts = np.argwhere(pred == 1)
    tgt_pts = np.argwhere(target == 1)

    if len(pred_pts) == 0 or len(tgt_pts) == 0:
        return np.nan

    hd1 = directed_hausdorff(pred_pts, tgt_pts)[0]
    hd2 = directed_hausdorff(tgt_pts, pred_pts)[0]
    return max(hd1, hd2)


def evaluate_auc(model, loader, device):
    """
    Evaluate AUC on a dataset.
    
    Args:
        model: Trained model
        loader: DataLoader for evaluation
        device: Device to run evaluation on
    
    Returns:
        Tuple of (fpr, tpr, auc_score)
    """
    model.eval()
    preds_all = []
    targets_all = []
    
    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            preds = model(imgs)

            preds_all.append((preds.cpu().numpy().ravel()).astype(np.float32))
            targets_all.append((masks.cpu().numpy().ravel() > 0.5).astype(np.uint8))

            del imgs, masks, preds
            torch.cuda.empty_cache()

    preds_all = np.concatenate(preds_all)
    targets_all = np.concatenate(targets_all)

    fpr, tpr, _ = roc_curve(targets_all, preds_all)
    auc_score = auc(fpr, tpr)
    return fpr, tpr, auc_score


def evaluate_test(model, loader, device):
    """
    Comprehensive evaluation including Dice, AUC, and Hausdorff distance.
    
    Args:
        model: Trained model
        loader: DataLoader for test set
        device: Device to run evaluation on
    
    Returns:
        Tuple of (mean_dice, auc_score, mean_hausdorff)
    """
    model.eval()
    dice_scores = []
    hausdorff_scores = []
    preds_all = []
    targets_all = []

    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            preds = model(imgs)

            # Store for AUC
            preds_all.append(torch.sigmoid(preds).cpu().numpy().ravel())
            targets_all.append((masks.cpu().numpy() > 0.5).astype(np.uint8).ravel())

            for i in range(imgs.size(0)):
                d = dice_score(preds[i], masks[i])
                dice_scores.append(d)

                p_bin = (torch.sigmoid(preds[i]) > 0.5).cpu().numpy().astype(np.uint8)
                t_bin = masks[i].cpu().numpy().astype(np.uint8)
                hd = hausdorff_distance(p_bin, t_bin)
                hausdorff_scores.append(hd)

    # AUC over entire set
    preds_all = np.concatenate(preds_all)
    targets_all = np.concatenate(targets_all)
    fpr, tpr, _ = roc_curve(targets_all, preds_all)
    auc_score = auc(fpr, tpr)

    return np.nanmean(dice_scores), auc_score, np.nanmean(hausdorff_scores)
