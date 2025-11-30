"""
Visualization utilities for training and evaluation.
"""
import torch
import matplotlib.pyplot as plt
import random


def visualize_results(model, loader, loss_history, device):
    """
    Visualize model predictions and training loss.
    
    Args:
        model: Trained model
        loader: DataLoader to get samples from
        loss_history: List of training losses
        device: Device model is on
    """
    model.eval()
    imgs, masks = next(iter(loader))
    imgs = imgs.to(device)
    preds = torch.sigmoid(model(imgs)).cpu().detach()

    # Pick random sample
    idx = random.randint(0, imgs.shape[0] - 1)

    img = imgs[idx].cpu().squeeze()
    mask = masks[idx].cpu().squeeze()
    pred = preds[idx].squeeze()

    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title("Image")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap='gray')
    plt.title("Ground Truth")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(pred, cmap='gray')
    plt.title("Prediction")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('outputs/prediction_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Loss Curve
    plt.figure()
    plt.plot(loss_history)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig('outputs/training_loss.png', dpi=150, bbox_inches='tight')
    plt.show()


def visualize_sample(model, loader, device, index=None):
    """
    Visualize a single sample prediction.
    
    Args:
        model: Trained model
        loader: DataLoader to get samples from
        device: Device model is on
        index: Optional index to visualize (default: middle sample)
    """
    model.eval()
    imgs, masks = next(iter(loader))
    imgs = imgs.to(device)

    with torch.no_grad():
        preds = model(imgs)
        preds = torch.sigmoid(preds)  # Ensure probabilities
        preds = (preds > 0.5).float()  # Threshold to 0/1

    # If no index provided, use the middle slice
    if index is None:
        index = imgs.shape[0] // 2

    img = imgs[index, 0].cpu().numpy()
    mask = masks[index, 0].cpu().numpy()
    pred = preds[index, 0].cpu().numpy()

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.title("Image")
    plt.imshow(img, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title("Ground Truth Mask")
    plt.imshow(mask, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title("Predicted Mask")
    plt.imshow(pred, cmap='gray')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('outputs/sample_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()


def visualize_nifti_slice(path, title="Volume Slice"):
    """
    Visualize a slice from a NIfTI file.
    
    Args:
        path: Path to NIfTI file
        title: Title for the plot
    """
    import nibabel as nib
    
    nii = nib.load(path)
    volume = nii.get_fdata()
    print(f"Volume shape: {volume.shape}")

    mid = volume.shape[2] // 2
    plt.imshow(volume[:, :, mid], cmap='gray')
    plt.title(f"{title} - Slice {mid}")
    plt.axis('off')
    plt.show()
