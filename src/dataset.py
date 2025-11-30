"""
Dataset class for loading NIfTI medical imaging files.
"""
import torch
from torch.utils.data import Dataset
import nibabel as nib
import numpy as np
import os


class NiiSliceDataset(Dataset):
    """
    Dataset for loading 2D slices from 3D NIfTI volumes.
    
    Args:
        img_folder (str): Path to folder containing image volumes
        mask_folder (str): Path to folder containing mask volumes
        transform (callable, optional): Optional transform to apply to images and masks
    """
    
    def __init__(self, img_folder, mask_folder, transform=None):
        self.img_folder = img_folder
        self.mask_folder = mask_folder
        self.transform = transform

        # List files (adjust extension filter if needed)
        self.img_files = sorted([
            f for f in os.listdir(img_folder) 
            if f.endswith(".nii") or f.endswith(".nii.gz")
        ])
        assert len(self.img_files) > 0, "No files found in image folder"

        # Preload index mapping to avoid expensive work in __getitem__
        self.slice_index = []
        print(f"Loading dataset from {img_folder}...")
        for fn in self.img_files:
            img_path = os.path.join(img_folder, fn)
            img_vol = nib.load(img_path).get_fdata()
            n_slices = img_vol.shape[2]
            for s in range(n_slices):
                self.slice_index.append((fn, s))
        print(f"Found {len(self.slice_index)} slices from {len(self.img_files)} volumes")

    def __len__(self):
        return len(self.slice_index)

    def __getitem__(self, idx):
        fn, s = self.slice_index[idx]
        img_path = os.path.join(self.img_folder, fn)
        mask_path = os.path.join(self.mask_folder, fn)
        
        img_vol = nib.load(img_path).get_fdata()
        mask_vol = nib.load(mask_path).get_fdata()

        img = img_vol[:, :, s].astype(np.float32)
        mask = mask_vol[:, :, s].astype(np.float32)

        # Normalize image per-slice to 0-1
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        # Convert mask to binary 0/1
        mask = (mask > 0).astype(np.float32)

        # Convert to tensors with channel dim
        img = torch.from_numpy(img).unsqueeze(0)   # shape 1,H,W
        mask = torch.from_numpy(mask).unsqueeze(0)

        if self.transform:
            img = self.transform(img)
            mask = self.transform(mask)

        return img, mask
