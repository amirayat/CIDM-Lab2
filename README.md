# CIDM Lab 2: Computer Vision

A Jupyter notebook-based computer vision lab exploring four tasks:

1. **Image classification** with transfer learning using ResNet50.
2. **Object detection** using YOLOv8n.
3. **Monocular depth estimation** using Depth Anything V2.
4. **Optical flow estimation** using RAFT.

The notebook is implemented in [code.ipynb](code.ipynb) and includes training, evaluation, and visualization outputs.

## Tasks

### 1. Image Classification

- Uses a pre-trained ResNet50 model with ImageNet weights.
- Freezes the convolutional layers and trains a new three-class classifier.
- Supports `laptop`, `shampoo`, and `shoe` images.
- Splits the dataset into 70% training, 15% validation, and 15% testing.
- Reports training and validation loss, test accuracy, and a confusion matrix.

### 2. Object Detection

- Fine-tunes a pre-trained YOLOv8n model.
- Trains for up to 100 epochs with early stopping disabled.
- Evaluates the model with precision, recall, mAP@50, and mAP@50-95.
- Saves training plots and a confusion matrix under `part2_runs/yolo_training_fixed/`.

### 3. Monocular Depth Estimation

- Uses the `depth-anything/Depth-Anything-V2-Small-hf` model.
- Generates depth maps for a set of images.
- Compares estimated distances with measured distances.
- Uses one reference object per image to calibrate relative depth values.

### 4. Optical Flow Estimation

- Uses the pre-trained `RAFT-Large` model.
- Estimates motion between three pairs of frames.
- Visualizes frame pairs, motion vectors, and optical-flow magnitude.
- Compares RAFT displacement predictions with manually measured pixel displacement.

## Project Structure

```text
.
├── code.ipynb
├── README.md
└── dataset/
    ├── part1/
    │   ├── laptop/
    │   ├── shampoo/
    │   └── shoe/
    ├── part2/
    │   └── part2_yolo/
    │       ├── data.yaml
    │       └── images/
    │           ├── train/
    │           └── val/
    ├── part3/
    └── part4/
```

The `dataset/` directory is not included in this repository. Add the lab dataset before running the notebook. Images in `dataset/part1/` must be organized into nested or direct subfolders named `laptop`, `shampoo`, and `shoe`.

## Requirements

- Python 3
- Jupyter Notebook or JupyterLab
- Internet access for downloading pre-trained model weights
- Optional NVIDIA GPU with CUDA support

The notebook uses:

- PyTorch and torchvision
- Ultralytics
- Transformers
- OpenCV
- Pillow
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn

## Setup

Clone or download the project, enter it, and create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyter torch torchvision ultralytics transformers \
  opencv-python matplotlib numpy pandas seaborn scikit-learn pillow
```

On a system with CUDA available, install a PyTorch build that matches your CUDA toolkit. If no compatible GPU is available, the notebook will fall back to CPU.

## Running the Notebook

Start Jupyter from the project directory:

```bash
jupyter notebook code.ipynb
```

Run the cells in order. The notebook will:

- Download pre-trained model weights when needed.
- Read data from the relative `dataset/` paths.
- Train and evaluate the models.
- Display plots directly in the notebook.
- Save YOLO training artifacts in `part2_runs/yolo_training_fixed/`.

## Notes

- The YOLO section requires `dataset/part2/part2_yolo/data.yaml` to point to valid training and validation directories.
- Depth-estimation pixel coordinates are hard-coded for the lab's source images.
- Optical-flow and depth estimates are affected by image resizing and the quality of the provided frames.
- The notebook can be memory-intensive. A GPU is recommended, especially for YOLO and RAFT.
