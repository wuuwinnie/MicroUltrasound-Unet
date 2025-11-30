# Configuration file for UNet training
# Copy this to config.py and modify as needed

# Data paths
DATA_PATH = "data/Micro_Ultrasound_Prostate_Segmentation_Dataset_Mini"

# Training hyperparameters
BATCH_SIZE = 4
N_EPOCHS = 50
LEARNING_RATE = 1e-4
NUM_WORKERS = 2

# Model parameters
N_CLASSES = 1  # Binary segmentation

# Loss weights
BCE_WEIGHT = 0.5
DICE_WEIGHT = 0.5

# Checkpoint saving
SAVE_EVERY = 5  # Save checkpoint every N epochs

# Image processing
IMAGE_SIZE = (256, 256)

# Device
# Will auto-detect CUDA if available, otherwise CPU
