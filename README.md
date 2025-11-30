# UNet Prostate Segmentation

PyTorch implementation of 2D U-Net for micro-ultrasound prostate segmentation.

## Project Structure

```
unet_project/
├── src/
│   ├── dataset.py        # NIfTI dataset loader
│   ├── model.py          # UNet architecture
│   ├── losses.py         # Loss functions (Dice, BCE)
│   ├── metrics.py        # Evaluation metrics (Dice, AUC, Hausdorff)
│   └── visualization.py  # Plotting utilities
├── data/                 # Place your dataset here
├── outputs/              # Model checkpoints and visualizations
├── train.py             # Training script
├── evaluate.py          # Evaluation script
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Setup

1. Clone this repository:
```bash
git clone <your-repo-url>
cd unet_project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Prepare your data:
   - Place your dataset in the `data/` directory with the following structure:
   ```
   data/Micro_Ultrasound_Prostate_Segmentation_Dataset_Mini/
   ├── train/
   │   ├── micro_ultrasound_scans/
   │   └── expert_annotations/
   ├── val/
   │   ├── micro_ultrasound_scans/
   │   └── expert_annotations/
   └── test/
       ├── micro_ultrasound_scans/
       └── expert_annotations/
   ```

## Usage

### Training

Train the model with default parameters:
```bash
python train.py --data_path data/Micro_Ultrasound_Prostate_Segmentation_Dataset_Mini
```

Training options:
```bash
python train.py \
  --data_path <path-to-dataset> \
  --batch_size 4 \
  --n_epochs 50 \
  --learning_rate 1e-4 \
  --num_workers 2 \
  --save_every 5
```

### Evaluation

Evaluate a trained model:
```bash
python evaluate.py \
  --model_path outputs/final_model.pt \
  --data_path data/Micro_Ultrasound_Prostate_Segmentation_Dataset_Mini \
  --visualize
```

## Model Architecture

The implementation uses a standard 2D U-Net with:
- Encoder: 3 levels with double convolution blocks
- Decoder: Skip connections and transposed convolutions
- Output: Single channel binary segmentation

## Loss Function

Combined loss:
- 50% Binary Cross-Entropy with Logits
- 50% Dice Loss

## Evaluation Metrics

- **Dice Score**: Overlap between prediction and ground truth
- **AUC (Area Under ROC Curve)**: Overall classification performance
- **Hausdorff Distance**: Maximum boundary distance error

## Dataset

This project expects NIfTI format (`.nii` or `.nii.gz`) medical imaging files:
- Input: Micro-ultrasound scans
- Target: Expert annotations (binary masks)

Each 3D volume is sliced into 2D images for training.

## Output

Training produces:
- Model checkpoints in `outputs/`
- Training loss plot
- Prediction visualizations
- Final test metrics

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- See `requirements.txt` for package versions

## Citation

If you use this code, please cite the original U-Net paper:
```
Ronneberger, O., Fischer, P., & Brox, T. (2015). 
U-Net: Convolutional Networks for Biomedical Image Segmentation. 
MICCAI 2015.
```

## License

MIT License
