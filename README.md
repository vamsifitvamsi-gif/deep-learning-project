# Deep Learning Project

This project implements an image classification model using PyTorch and the FashionMNIST dataset.

## What is included

- `train.py`: trains a convolutional neural network on FashionMNIST
- `requirements.txt`: Python dependencies
- `results/`: generated after running the training script
  - `metrics.png`: training and validation loss/accuracy plots
  - `predictions.png`: sample test image predictions
  - `fashion_mnist_cnn.pth`: saved model weights

## Setup

1. Create a Python environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run training

```bash
python train.py
```

The script downloads FashionMNIST, trains a small CNN, saves the model weights, and exports visualizations to `results/`.

## Notes

- The model is intentionally lightweight for fast execution on CPU.
- Use a GPU-enabled environment if available for faster training.
