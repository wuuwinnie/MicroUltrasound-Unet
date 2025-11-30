"""
Training script for UNet prostate segmentation model.
"""
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm
import os
import argparse

from src.dataset import NiiSliceDataset
from src.model import UNet2D
from src.losses import combined_loss
from src.metrics import evaluate_auc, evaluate_test
from src.visualization import visualize_results, visualize_sample


def train_model(config):
    """
    Train the UNet model.
    
    Args:
        config: Dictionary containing training configuration
    """
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs('outputs', exist_ok=True)
    
    # Data paths
    BASE = '/data/Micro_Ultrasound_Prostate_Segmentation_Dataset'
    train_img_dir = os.path.join(BASE, "train/micro_ultrasound_scans")
    train_mask_dir = os.path.join(BASE, "train/expert_annotations")
    val_img_dir = os.path.join(BASE, "val/micro_ultrasound_scans")
    val_mask_dir = os.path.join(BASE, "val/expert_annotations")
    test_img_dir = os.path.join(BASE, "test/micro_ultrasound_scans")
    test_mask_dir = os.path.join(BASE, "test/expert_annotations")

    # Define transformation to resize images and masks
    image_transform = transforms.Resize((256, 256), antialias=True)

    # Create datasets
    print("\nLoading datasets...")
    train_ds = NiiSliceDataset(train_img_dir, train_mask_dir, transform=image_transform)
    val_ds = NiiSliceDataset(val_img_dir, val_mask_dir, transform=image_transform)
    test_ds = NiiSliceDataset(test_img_dir, test_mask_dir, transform=image_transform)

    # Create dataloaders
    train_loader = DataLoader(
        train_ds, 
        batch_size=config['batch_size'], 
        shuffle=True, 
        num_workers=config['num_workers']
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=config['batch_size'], 
        shuffle=False, 
        num_workers=config['num_workers']
    )
    test_loader = DataLoader(
        test_ds, 
        batch_size=config['batch_size'], 
        shuffle=False, 
        num_workers=config['num_workers']
    )

    # Initialize model
    model = UNet2D().to(device)
    print(f"\nModel initialized with {sum(p.numel() for p in model.parameters()):,} parameters")

    # Setup optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])

    # Training loop
    loss_history = []
    n_epochs = config['n_epochs']
    
    print(f"\nStarting training for {n_epochs} epochs...\n")

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0

        # Training
        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}"):
            imgs = imgs.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            preds = model(imgs)
            
            loss = combined_loss(preds, masks)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            # Free memory
            del imgs, masks, preds, loss
            torch.cuda.empty_cache()

        avg_loss = epoch_loss / len(train_loader)
        loss_history.append(avg_loss)

        # Validation
        with torch.no_grad():
            fpr, tpr, auc_score = evaluate_auc(model, val_loader, device)

        print(f"Epoch {epoch+1}/{n_epochs} | Loss: {avg_loss:.4f} | Val AUC: {auc_score:.4f}")

        # Save checkpoint
        if (epoch + 1) % config['save_every'] == 0:
            checkpoint_path = f"outputs/model_epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")

    # Final evaluation on test set
    print("\nRunning final evaluation on test set...")
    test_dice, test_auc, test_hd = evaluate_test(model, test_loader, device)

    print("\n===== FINAL TEST RESULTS =====")
    print(f"Dice Score:          {test_dice:.4f}")
    print(f"AUC:                 {test_auc:.4f}")
    print(f"Hausdorff Distance:  {test_hd:.4f}")

    # Save final model
    final_model_path = "outputs/final_model.pt"
    torch.save(model.state_dict(), final_model_path)
    print(f"\nFinal model saved to {final_model_path}")

    # Visualize results
    print("\nGenerating visualizations...")
    visualize_results(model, val_loader, loss_history, device)
    visualize_sample(model, val_loader, device)

    return model, loss_history


def main():
    parser = argparse.ArgumentParser(description='Train UNet for prostate segmentation')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for training')
    parser.add_argument('--n_epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='Number of workers for data loading')
    parser.add_argument('--save_every', type=int, default=5,
                        help='Save checkpoint every N epochs')
    
    args = parser.parse_args()
    
    config = {
        'data_path': args.data_path,
        'batch_size': args.batch_size,
        'n_epochs': args.n_epochs,
        'learning_rate': args.learning_rate,
        'num_workers': args.num_workers,
        'save_every': args.save_every,
    }
    
    train_model(config)


if __name__ == '__main__':
    main()
