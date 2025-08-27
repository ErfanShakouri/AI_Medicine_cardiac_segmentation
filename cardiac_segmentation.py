# Extract the Heart dataset tar file
!tar -xvf "/Heart/Task02_Heart.tar" -C "/Heart/"

# Install required libraries
!pip install nibabel celluloid torchmetrics pytorch_lightning  # For NIfTI processing, animation, metrics, and deep learning
!pip install imgaug -U  # For image augmentation

# Import required libraries
import torch  
import torchvision  
import torchmetrics  
import cv2  
import imgaug  
import numpy as np  
import pandas as pd  
import nibabel as nib  
import matplotlib.pyplot as plt  
import imgaug.augmenters as iaa  
import pytorch_lightning as pl  
from pathlib import Path 
from tqdm.notebook import tqdm  
from imgaug.augmentables.segmaps import SegmentationMapsOnImage  
from celluloid import Camera 
from IPython.display import HTML  
from torchvision import transforms  
from pytorch_lightning.callbacks import ModelCheckpoint  
from pytorch_lightning.loggers import TensorBoardLogger  

# Define paths for training images and labels
root = Path('imagesTr/')
label = Path('labelsTr/')

# Function to convert image path to corresponding label path
def change_img_to_lbl_path(path):
    parts = list(path.parts)
    parts[parts.index('imagesTr')] = 'labelsTr'  # Replace 'imagesTr' with 'labelsTr'
    return Path(*parts)

# Load a sample image and its corresponding label
sample_path = list(root.glob('la*'))[0]  # Get the first file matching 'la*'
sample_path_lbl = change_img_to_lbl_path(sample_path)  # Get corresponding label path
sample_path, sample_path_lbl

# Load NIfTI data and label
data = nib.load(sample_path)
label = nib.load(sample_path_lbl)

# Extract image and mask data
mri = data.get_fdata()  # Get MRI image data as a NumPy array
mask = label.get_fdata().astype(np.uint8)  # Get mask data and convert to uint8

# Check the axis orientation of the MRI image
nib.aff2axcodes(data.affine)

# Create an animation of MRI slices with overlaid masks
fig = plt.figure()
camera = Camera(fig)
for i in range(mri.shape[2]):  # Iterate through slices
    plt.imshow(mri[:, :, i], cmap="gray")  # Display MRI slice
    mask_ = np.ma.masked_where(mask[:, :, i] == 0, mask[:, :, i])  # Mask where value is 0
    plt.imshow(mask_, alpha=0.6, cmap="autumn")  # Overlay mask
    camera.snap()
animation = camera.animate()
HTML(animation.to_html5_video())  # Display animation as HTML5 video

# Function to normalize image data using mean and standard deviation
def normalize(full_volume):
    mu = full_volume.mean()
    std = np.std(full_volume)
    normalized = (full_volume - mu) / std  # Z-score normalization
    return normalized

# Function to standardize normalized data to [0, 1]
def standardize(normalized):
    standardized = (normalized - normalized.min()) / (normalized.max() - normalized.min())
    return standardized

# Get all MRI files matching 'la*'
all_files = list(root.glob("la*"))
len(all_files)  # Print number of files

# Define path for preprocessed data
save_root = Path("Preprocessed")

# Preprocess MRI and label data, save as NumPy arrays
for counter, path_to_mri_data in enumerate(tqdm(all_files)):
    path_to_lbl = change_img_to_lbl_path(path_to_mri_data)  # Get corresponding label path
    mri = nib.load(path_to_mri_data)  # Load MRI
    assert nib.aff2axcodes(mri.affine) == ('R', 'A', 'S')  # Verify orientation
    mri_data = mri.get_fdata()  # Extract MRI data
    lbl = nib.load(path_to_lbl)  # Load label
    lbl_data = lbl.get_fdata().astype(np.uint8)  # Extract label data

    # Crop MRI and label data
    mri_data = mri_data[32:-32, 32:-32]
    lbl_data = lbl_data[32:-32, 32:-32]

    # Normalize and standardize MRI data
    normalized_mri_data = normalize(mri_data)
    standardized_mri_data = standardize(normalized_mri_data)

    # Assign to train or validation set
    if counter < 17:
        current_path = save_root / "train" / str(counter)
    else:
        current_path = save_root / "val" / str(counter)

    # Save each slice and its mask
    for i in range(standardized_mri_data.shape[-1]):
        slice = standardized_mri_data[:, :, i]
        mask = lbl_data[:, :, i]
        slice_path = current_path / "data"
        mask_path = current_path / "masks"
        slice_path.mkdir(parents=True, exist_ok=True)
        mask_path.mkdir(parents=True, exist_ok=True)
        np.save(slice_path / str(i), slice)  # Save slice
        np.save(mask_path / str(i), mask)  # Save mask

# Load and visualize a sample preprocessed slice and mask
path = Path("Preprocessed/train/1")
file = '60.npy'
slice = np.load(path / "data" / file)  # Load slice
mask = np.load(path / "masks" / file)  # Load mask
plt.figure(figsize=(10, 10))
plt.imshow(slice, cmap='bone')  # Display slice
mask_ = np.ma.masked_where(mask == 0, mask)  # Mask where value is 0
plt.imshow(mask_, alpha=0.6, cmap='autumn')  # Overlay mask

# Custom dataset class for cardiac MRI segmentation
class CardiacDataset(torch.utils.data.Dataset):
    def __init__(self, root, augment_params):
        self.all_files = self.extract_files(root)  # Extract all slice files
        self.augment_params = augment_params  # Augmentation parameters

    @staticmethod
    def extract_files(root):
        files = []
        for subject in root.glob("*"):
            slice_path = subject / "data"
            for slice in slice_path.glob("*"):
                files.append(slice)  # Collect all slice files
        return files

    @staticmethod
    def change_img_to_label_path(path):
        parts = list(path.parts)
        parts[parts.index("data")] = "masks"  # Replace 'data' with 'masks'
        return Path(*parts)

    def augment(self, slice, mask):
        random_seed = torch.randint(0, 1000000, (1,))[0].item()  # Random seed for reproducibility
        imgaug.seed(random_seed)
        mask = SegmentationMapsOnImage(mask, mask.shape)  # Create segmentation map
        slice_aug, mask_aug = self.augment_params(image=slice, segmentation_maps=mask)  # Apply augmentation
        mask_aug = mask_aug.get_arr()  # Extract augmented mask
        return slice_aug, mask_aug

    def __len__(self):
        return len(self.all_files)

    def __getitem__(self, idx):
        file_path = self.all_files[idx]
        mask_path = self.change_img_to_label_path(file_path)  # Get corresponding mask path
        slice = np.load(file_path).astype(np.float32)  # Load slice
        mask = np.load(mask_path)  # Load mask
        if self.augment_params:
            slice, mask = self.augment(slice, mask)  # Apply augmentation
        return np.expand_dims(slice, 0), np.expand_dims(mask, 0)  # Add channel dimension

# Define augmentation pipeline
seq = iaa.Sequential([
    iaa.Affine(scale=(0.85, 1.15), rotate=(-45, 45)),  # Affine transformations
    iaa.ElasticTransformation()  # Elastic transformations
])

# Create dataset for visualization
path = Path("Preprocessed/train/")
dataset = CardiacDataset(path, seq)

# Visualize augmented slices and masks
fig, ax = plt.subplots(5, 5, figsize=(10, 10))
for i in range(5):
    for j in range(5):
        slice, mask = dataset[67]  # Get specific sample
        mask_ = np.ma.masked_where(mask == 0, mask)  # Mask where value is 0
        ax[i][j].imshow(slice[0], cmap="bone")  # Display slice
        ax[i][j].imshow(mask_[0], cmap="autumn")  # Overlay mask
plt.tight_layout()

# Define DoubleConv block for U-Net
class DoubleConv(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.step = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, out_channels, 3, padding=1),  # Convolution
            torch.nn.ReLU(),  # Activation
            torch.nn.Conv2d(out_channels, out_channels, 3, padding=1),  # Convolution
            torch.nn.ReLU()  # Activation
        )

    def forward(self, X):
        return self.step(X)

# Define U-Net architecture
class UNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = DoubleConv(1, 64)  # Encoder layer 1
        self.layer2 = DoubleConv(64, 128)  # Encoder layer 2
        self.layer3 = DoubleConv(128, 256)  # Encoder layer 3
        self.layer4 = DoubleConv(256, 512)  # Bottleneck
        self.layer5 = DoubleConv(512 + 256, 256)  # Decoder layer 1
        self.layer6 = DoubleConv(256 + 128, 128)  # Decoder layer 2
        self.layer7 = DoubleConv(128 + 64, 64)  # Decoder layer 3
        self.layer8 = torch.nn.Conv2d(64, 1, 1)  # Final convolution
        self.maxpool = torch.nn.MaxPool2d(2)  # Max pooling

    def forward(self, x):
        x1 = self.layer1(x)  # Encoder path
        x1m = self.maxpool(x1)
        x2 = self.layer2(x1m)
        x2m = self.maxpool(x2)
        x3 = self.layer3(x2m)
        x3m = self.maxpool(x3)
        x4 = self.layer4(x3m)
        x5 = torch.nn.Upsample(scale_factor=2, mode="bilinear")(x4)  # Decoder path
        x5 = torch.cat([x5, x3], dim=1)  # Skip connection
        x5 = self.layer5(x5)
        x6 = torch.nn.Upsample(scale_factor=2, mode="bilinear")(x5)
        x6 = torch.cat([x6, x2], dim=1)
        x6 = self.layer6(x6)
        x7 = torch.nn.Upsample(scale_factor=2, mode="bilinear")(x6)
        x7 = torch.cat([x7, x1], dim=1)
        x7 = self.layer7(x7)
        ret = self.layer8(x7)  # Final output
        return ret

# Create training and validation datasets
train_path = Path("Preprocessed/train/")
val_path = Path("Preprocessed/val")
train_dataset = CardiacDataset(train_path, seq)
val_dataset = CardiacDataset(val_path, None)

# Define data loaders
batch_size = 8
num_workers = 2
train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True
)
val_loader = torch.utils.data.DataLoader(
    val_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False
)

# Define Dice loss for segmentation
class DiceLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, mask):
        pred = torch.flatten(pred)
        mask = torch.flatten(mask)
        counter = (pred * mask).sum()  # Intersection
        denum = pred.sum() + mask.sum() + 1e-8  # Union + epsilon
        dice = (2 * counter) / denum  # Dice coefficient
        return 1 - dice  # Dice loss

# Define PyTorch Lightning module for atrium segmentation
class AtriumSegmentation(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = UNet()  # Initialize U-Net
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)  # Adam optimizer
        self.loss_fn = DiceLoss()  # Dice loss function

    def forward(self, data):
        return torch.sigmoid(self.model(data))  # Apply sigmoid to model output

    def training_step(self, batch, batch_idx):
        mri, mask = batch
        mask = mask.float()
        pred = self(mri)
        loss = self.loss_fn(pred, mask)  # Compute Dice loss
        self.log("Train Dice", loss)  # Log training loss
        if batch_idx % 50 == 0:
            self.log_images(mri.cpu(), pred.cpu(), mask.cpu(), "Train")  # Log images
        return loss

    def validation_step(self, batch, batch_idx):
        mri, mask = batch
        mask = mask.float()
        pred = self(mri)
        loss = self.loss_fn(pred, mask)  # Compute Dice loss
        self.log("Val Dice", loss)  # Log validation loss
        if batch_idx % 2 == 0:
            self.log_images(mri.cpu(), pred.cpu(), mask.cpu(), "Val")  # Log images
        return loss

    def log_images(self, mri, pred, mask, name):
        pred = pred > 0.5  # Threshold predictions
        fig, axis = plt.subplots(1, 2)
        axis[0].imshow(mri[0][0], cmap="bone")  # Display MRI
        mask_ = np.ma.masked_where(mask[0][0] == 0, mask[0][0])  # Mask ground truth
        axis[0].imshow(mask_, alpha=0.6)  # Overlay ground truth
        axis[1].imshow(mri[0][0], cmap="bone")  # Display MRI
        mask_ = np.ma.masked_where(pred[0][0] == 0, pred[0][0])  # Mask prediction
        axis[1].imshow(mask_, alpha=0.6)  # Overlay prediction
        self.logger.experiment.add_figure(name, fig, self.global_step)  # Log to TensorBoard

    def configure_optimizers(self):
        return [self.optimizer]

# Set random seed for reproducibility
torch.manual_seed(0)
model = AtriumSegmentation()

# Define checkpoint callback to save best models
checkpoint_callback = ModelCheckpoint(
    monitor='Val Dice',
    save_top_k=10,
    mode='min'
)

# Initialize trainer
gpus = 1
trainer = pl.Trainer(
    gpus=gpus,
    logger=TensorBoardLogger(save_dir="./logs"),
    log_every_n_steps=1,
    callbacks=checkpoint_callback,
    max_epochs=3
)

# Suppress warnings
import warnings
warnings.filterwarnings("ignore")

# Train the model
trainer.fit(model, train_loader, val_loader)

# Load the best checkpoint
model = AtriumSegmentation.load_from_checkpoint("logs/lightning_logs/version_5/checkpoints/epoch=9-step=2420.ckpt")
model.eval()
model.to(device)  # Move to GPU if available

# Evaluate on validation dataset
prediction = []
labels = []
for slice, label in tqdm(val_dataset):
    slice = torch.tensor(slice).to(device).unsqueeze(0)  # Add batch dimension
    with torch.no_grad():
        pred = model(slice)  # Get prediction
    prediction.append(pred.cpu().numpy())  # Store prediction
    labels.append(label)  # Store label
prediction = np.array(prediction)
labels = np.array(labels)

# Compute Dice loss on validation set
model.loss_fn(torch.from_numpy(prediction), torch.from_numpy(labels))

# Compute Dice score
dice_score = 1 - DiceLoss()(torch.from_numpy(prediction), torch.from_numpy(prediction).unsqueeze(0).float())
dice_score

# Load and preprocess a test subject
subject = Path("/heart/Task02_Heart/imagesTs/la_008.nii.gz")
subject_mri = nib.load(subject).get_fdata()
subject_mri = subject_mri[32:-32, 32:-32]  # Crop
standardized_scan = standardize(normalize(subject_mri))  # Normalize and standardize
standardized_scan.shape

# Predict on test subject
preds = []
for i in range(standardized_scan.shape[-1]):
    slices = standardized_scan[:, :, i]
    with torch.no_grad():
        pred = model(torch.tensor(slices).unsqueeze(0).unsqueeze(0).float().to(device))[0][0]  # Predict
        pred = pred > 0.5  # Threshold
    preds.append(pred.cpu())  # Store prediction

# Create animation of test predictions
fig = plt.figure()
camera = Camera(fig)
for i in range(standardized_scan.shape[-1]):
    plt.imshow(standardized_scan[:, :, i], cmap="bone")  # Display MRI slice
    mask = np.ma.masked_where(preds[i] == 0, preds[i])  # Mask prediction
    plt.imshow(mask, alpha=0.5)  # Overlay prediction
    camera.snap()
animation = camera.animate()
HTML(animation.to_html5_video())  # Display animation