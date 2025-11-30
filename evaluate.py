"""
Evaluation script for trained UNet model.
"""
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import os
import argparse

from src.dataset import NiiSliceDataset
from src.model import UNet2D
from src.metrics import evaluate_test
from src.visualization import visualize_sample


def evaluate_model(config):
    """
    Evaluate a trained UNet model.
    
    Args:
        config: Dictionary containing evaluation configuration
    """
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data paths
    BASE = '/data/Micro_Ultrasound_Prostate_Segmentation_Dataset'
    test_img_dir = os.path.join(BASE, "test/micro_ultrasound_scans")
    test_mask_dir = os.path.join(BASE, "test/expert_annotations")

    # Define transformation
    image_transform = transforms.Resize((256, 256), antialias=True)

    # Create dataset
    print("\nLoading test dataset...")
    test_ds = NiiSliceDataset(test_img_dir, test_mask_dir, transform=image_transform)

    # Create dataloader
    test_loader = DataLoader(
        test_ds, 
        batch_size=config['batch_size'], 
        shuffle=False, 
        num_workers=config['num_workers']
    )

    # Load model
    model = UNet2D().to(device)
    checkpoint = torch.load(config['model_path'], map_location=device)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
    
    print(f"Model loaded from {config['model_path']}")

    # Evaluate
    print("\nEvaluating model on test set...")
    test_dice, test_auc, test_hd = evaluate_test(model, test_loader, device)

    print("\n===== TEST RESULTS =====")
    print(f"Dice Score:          {test_dice:.4f}")
    print(f"AUC:                 {test_auc:.4f}")
    print(f"Hausdorff Distance:  {test_hd:.4f}")

    # Visualize sample predictions
    if config['visualize']:
        print("\nGenerating visualizations...")
        visualize_sample(model, test_loader, device)


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained UNet model')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='Number of workers for data loading')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualization plots')
    
    args = parser.parse_args()
    
    config = {
        'model_path': args.model_path,
        'data_path': args.data_path,
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'visualize': args.visualize,
    }
    
    evaluate_model(config)


if __name__ == '__main__':
    main()
