"""
Quick start example for UNet training.
Modify the data_path to match your local setup.
"""
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import os

from src.dataset import NiiSliceDataset
from src.model import UNet2D
from src.losses import combined_loss
from src.metrics import evaluate_auc
from src.visualization import visualize_results


def quick_train():
    """Quick training example with minimal configuration."""
    
    # Configuration
    DATA_PATH = "data/Micro_Ultrasound_Prostate_Segmentation_Dataset_Mini"
    BATCH_SIZE = 4
    N_EPOCHS = 2  # Small number for quick testing
    LEARNING_RATE = 1e-4
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create outputs directory
    os.makedirs('outputs', exist_ok=True)
    
    # Paths
    train_img_dir = os.path.join(DATA_PATH, "train/micro_ultrasound_scans")
    train_mask_dir = os.path.join(DATA_PATH, "train/expert_annotations")
    val_img_dir = os.path.join(DATA_PATH, "val/micro_ultrasound_scans")
    val_mask_dir = os.path.join(DATA_PATH, "val/expert_annotations")
    
    # Transforms
    image_transform = transforms.Resize((256, 256), antialias=True)
    
    # Datasets
    print("\nLoading datasets...")
    train_ds = NiiSliceDataset(train_img_dir, train_mask_dir, transform=image_transform)
    val_ds = NiiSliceDataset(val_img_dir, val_mask_dir, transform=image_transform)
    
    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    # Model
    model = UNet2D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training
    loss_history = []
    print(f"\nTraining for {N_EPOCHS} epochs...\n")
    
    for epoch in range(N_EPOCHS):
        model.train()
        epoch_loss = 0.0
        
        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            preds = model(imgs)
            loss = combined_loss(preds, masks)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            del imgs, masks, preds, loss
            torch.cuda.empty_cache()
        
        avg_loss = epoch_loss / len(train_loader)
        loss_history.append(avg_loss)
        
        # Validation
        fpr, tpr, auc_score = evaluate_auc(model, val_loader, device)
        print(f"Epoch {epoch+1}/{N_EPOCHS} | Loss: {avg_loss:.4f} | Val AUC: {auc_score:.4f}")
    
    # Save model
    torch.save(model.state_dict(), "outputs/quick_model.pt")
    print("\nModel saved to outputs/quick_model.pt")
    
    # Visualize
    visualize_results(model, val_loader, loss_history, device)


if __name__ == '__main__':
    quick_train()
