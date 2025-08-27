# Cardiac MRI Segmentation

## Overview
This project implements a cardiac MRI segmentation pipeline using a U-Net model to segment the left atrium from MRI scans in NIfTI format. The pipeline includes data preprocessing, visualization, data augmentation, model training with PyTorch Lightning, and evaluation using Dice loss. The dataset is assumed to be from the Medical Segmentation Decathlon (Task02_Heart). The project preprocesses MRI and label data, trains a U-Net model, and visualizes segmentation results with animations.

## Prerequisites
To run this project, you need the following dependencies:
- Python 3.x
- `nibabel` (for reading NIfTI files)
- `celluloid` (for creating animations)
- `torch` (PyTorch deep learning framework)
- `torchvision` (for computer vision utilities)
- `torchmetrics` (for evaluation metrics)
- `pytorch_lightning` (for model training and management)
- `imgaug` (for image augmentation)
- `numpy` (for numerical operations)
- `pandas` (for handling data)
- `matplotlib` (for visualization)
- `opencv-python` (for image processing)
- `tqdm` (for progress bars)

Install the required libraries using:
```bash
pip install nibabel celluloid torch torchmetrics pytorch_lightning imgaug numpy pandas matplotlib opencv-python tqdm
```

## Dataset
The project expects a dataset structured like the Medical Segmentation Decathlon (Task02_Heart), including:
- A directory `imagesTr/` containing training MRI scans in NIfTI format (e.g., `la_*.nii.gz`).
- A directory `labelsTr/` containing corresponding segmentation masks.
- A test directory `imagesTs/` for test MRI scans.

You need to obtain the dataset (e.g., from the Medical Segmentation Decathlon) and place it in a directory accessible to the script. Update the `root` and `label` variables in the script to point to the `imagesTr/` and `labelsTr/` directories, respectively.

## Directory Structure
The script assumes the following structure after preprocessing:
```plaintext
dataset_root/
├── imagesTr/
│   ├── la_*.nii.gz
│   └── ...
├── labelsTr/
│   ├── la_*.nii.gz
│   └── ...
├── imagesTs/
│   ├── la_008.nii.gz
│   └── ...
├── Preprocessed/
│   ├── train/
│   │   ├── 0/
│   │   │   ├── data/
│   │   │   ├── masks/
│   │   ├── ...
│   ├── val/
│   │   ├── 17/
│   │   │   ├── data/
│   │   │   ├── masks/
│   │   ├── ...
├── logs/
│   ├── lightning_logs/
```

## Usage
1. Clone this repository to your local machine:
   ```bash
   git clone <https://github.com/ErfanShakouri/AI_Medicine_cardiac_segmentation.git>
   ```
2. Obtain the dataset and place it in a directory. Update the `root`, `label`, and test subject paths in the script as needed.
3. Extract the dataset tar file:
   ```bash
   tar -xvf /path/to/Task02_Heart.tar -C /path/to/destination/
   ```
4. Run the Python script:
   ```bash
   python cardiac_segmentation.py
   ```
5. The script will:
   - Load and visualize a sample MRI with its segmentation mask as an animation.
   - Preprocess MRI and label data by cropping, normalizing, and standardizing, then save as NumPy arrays in `Preprocessed/train/` and `Preprocessed/val/`.
   - Visualize a sample preprocessed slice with its mask.
   - Create a dataset with augmentation for training and no augmentation for validation.
   - Visualize augmented training samples.
   - Train a U-Net model for 3 epochs using PyTorch Lightning with Dice loss.
   - Log training and validation metrics and images to TensorBoard.
   - Evaluate the model on the validation set and compute Dice score.
   - Predict on a test MRI scan and visualize results as an animation.

## Output
- **Visualizations**:
  - Animation of a sample MRI with overlaid segmentation mask.
  - Visualization of a preprocessed slice with its mask.
  - 5x5 grid of augmented training samples with masks.
  - Animation of test predictions with overlaid segmentation masks.
- **Processed Data**: Cropped, normalized, and standardized slices and masks saved as `.npy` files in `Preprocessed/train/` and `Preprocessed/val/`.
- **Model Training**: Logs saved in `logs/lightning_logs/` and model checkpoints saved in `logs/lightning_logs/version_X/checkpoints/`.
- **Evaluation Metrics**: Dice score and loss computed on the validation set.

## Notes
- Ensure the dataset paths are correctly specified in the script.
- The script assumes a train/validation split at index 17. Adjust the split in the preprocessing loop if needed.
- The augmentation pipeline includes affine and elastic transformations. Modify the `seq` variable for different augmentations.
- The U-Net model is trained for 3 epochs. Adjust `max_epochs` in the trainer for longer training.
- GPU support is enabled if available; otherwise, the script falls back to CPU.
- The checkpoint path for evaluation is hardcoded. Update it to match the actual checkpoint location after training.
- The test subject path is hardcoded (`la_008.nii.gz`). Update it to match your test data.

