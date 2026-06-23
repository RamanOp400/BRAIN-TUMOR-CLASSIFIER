# Brain Tumor MRI Classification

This project implements a Deep Learning pipeline to classify brain MRI scans into four categories: **Glioma**, **Meningioma**, **No Tumor**, and **Pituitary**. It uses a pre-trained **EfficientNet-B0** model using PyTorch and serves the inference via a **FastAPI** web server.

## Features

- **Automated Dataset Download**: Fetches the Brain Tumor MRI dataset directly from Kaggle.
- **Transfer Learning**: Utilizes `EfficientNet_B0` from `torchvision.models` for high accuracy with fewer training epochs.
- **Custom Classifier**: Replaces the final classification head to output predictions for the 4 target classes.
- **REST API**: Serves the trained model using a lightweight `FastAPI` application for real-time predictions.

## Project Structure

- `Untitled56.ipynb` - The main PyTorch notebook consisting of:
  - Dataset downloading and preprocessing.
  - Model definitions and fine-tuning.
  - Training and testing loops.
  - Exporting the FastAPI `app.py` script.
- `app.py` *(Generated during notebook execution)* - The FastAPI backend script.
- `brain_tumor_model.pth` *(Generated during notebook execution)* - Saved model parameters.

## Requirements

Ensure you have the following packages installed:
```bash
pip install torch torchvision
pip install kagglehub matplotlib Pillow
pip install fastapi uvicorn python-multipart requests
```

## How to Run

### 1. Training the Model
Open the `Untitled56.ipynb` notebook and run the cells sequentially to:
1. Download the MRI imagery dataset via `kagglehub`.
2. Prepare data loaders with `EfficientNet_B0_Weights.DEFAULT.transforms()`.
3. Train the model (`batch_size=32`, `epochs=10`).
4. Save the trained weights to `brain_tumor_model.pth`.

### 2. Starting the API Server
The notebook writes out the `app.py` script and launches the FastAPI server. If you want to start it manually from the terminal:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```
*Note: Ensure your model file (`brain_tumor_model.pth`) is in the same directory.*

### 3. Making Predictions
You can test the server using `requests` in Python:

```python
import requests

url = "http://127.0.0.1:8000/predict"
with open("test_image.jpg", "rb") as f:
    files = {"file": f}
    response = requests.post(url, files=files)
    print(response.json())
```
**Expected Output:** `{"prediction": "No Tumor"}`

## Dataset
Dataset Source: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/mohiburrahmanrifat/brain-tumor-mri) by Mohibur Rahman Rifat.