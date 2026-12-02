# BSD3513 Lab Report 5: Image Classification with ResNet18

## 1. Project Overview

This project develops a CPU-based image classification web application using PyTorch, Torchvision and Streamlit.

The application uses a pre-trained ResNet18 deep learning model trained on the ImageNet dataset to classify uploaded images into different categories.

The system displays the top-five predicted classes together with their probabilities and visualises the results using a bar chart.

## 2. Objectives

- Understand the concept of computer vision and image recognition.
- Implement image classification using a pre-trained ResNet18 model.
- Apply image preprocessing and model inference using PyTorch.
- Develop an interactive web application using Streamlit.
- Display and analyse image classification results.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | Pre-trained ResNet18 model and image transformations |
| Streamlit | Web application interface |
| PIL | Image loading and processing |
| Pandas | Data handling |

## 4. Features

- Upload one or multiple JPG or PNG images.
- CPU-only model execution.
- Image preprocessing and RGB conversion.
- Image classification using pre-trained ResNet18.
- Display the top-five predicted classes.
- Display prediction probabilities.
- Visualise classification results using a bar chart.

## 5. How the System Works

1. User uploads an image through the Streamlit interface.
2. PIL reads the image and converts it into RGB format.
3. The image is resized and centre-cropped to 224 × 224 pixels.
4. Image values are normalised using the recommended ResNet18 transformations.
5. The processed image is converted into a PyTorch tensor.
6. The pre-trained ResNet18 model performs image classification using CPU inference.
7. Softmax converts the model outputs into probabilities.
8. The application displays the top-five predicted classes and their probabilities.
9. A bar chart visualises the prediction results.

## 6. Model Information

**Model:** ResNet18  
**Framework:** PyTorch  
**Pre-trained Weights:** ImageNet  
**Execution Device:** CPU  
**Number of Classes:** 1,000  
**Parameters:** Approximately 11.7 million

## 7. Limitations

- The model is limited to the 1,000 ImageNet categories.
- Similar objects or scenes may produce incorrect predictions.
- High prediction probabilities do not always indicate correct classifications.
- The model is not fine-tuned for a specific classification task.

## 8. How to Run the Application Locally

### Prerequisites

- Python installed.
- Git installed.
- Internet connection for downloading the pre-trained model weights.

### Installation

Clone the repository:

    git clone https://github.com/gabriellynnorwie25/Image-Classification-with-ResNet-18.git

Navigate to the project folder:

    cd Image-Classification-with-ResNet-18

Install the required libraries:

    pip install -r requirements.txt

Run the Streamlit application:

    streamlit run "LAB REPORT 5 IAI.py"


## 9. Live Application

**Streamlit Application:**

https://image-classification-with-resnet-18-bxzdbumhs86wczwzusendl.streamlit.app/

