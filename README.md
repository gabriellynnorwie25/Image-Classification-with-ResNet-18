# BSD3513 Lab Report 5: Image Classification with ResNet18

A CPU-only web app that classifies uploaded images using a pre-trained ResNet18 model, built with PyTorch and Streamlit.

**Live app:** https://image-classification-with-resnet-18-bxzdbumhs86wczwzusendl.streamlit.app/

## Features
- Upload one or more JPG or PNG images
- Runs on CPU only
- Shows the top-5 predicted classes and probabilities
- Visualises the probabilities in a bar chart

## How to run locally
```bash
pip install -r requirements.txt
streamlit run LAB REPORT 5 IAI.py
```
The first run needs internet access to download the model weights.

## How it works
1. Upload an image
2. Convert it to RGB
3. Resize, crop to 224 x 224 and normalise
4. Run inference with ResNet18 without gradient computation
5. Apply softmax
6. Display the top-5 predictions and bar chart




## Limitations
The model can only predict the 1,000 ImageNet classes and may confuse similar scenes.
