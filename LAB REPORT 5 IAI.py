import streamlit as st
import torch
import pandas as pd
from torchvision import models
from PIL import Image

# Step 1: page configuration
st.set_page_config(page_title="Image Classification with ResNet-18", layout="centered")
st.title("Simple Image Classification Web App")
st.write("Using PyTorch ResNet-18 (pre-trained on ImageNet) + Streamlit")

# Step 3: CPU only
device = torch.device("cpu")


# Step 4: load the pre-trained model in evaluation mode
@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights).to(device)
    model.eval()
    return model, weights


model, weights = load_model()
labels = weights.meta["categories"]

# Step 5: recommended preprocessing for these weights
preprocess = weights.transforms()

# Step 6: upload one or more images
uploaded_files = st.file_uploader(
    "Upload images (jpg/png)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
)

if not uploaded_files:
    st.info("Please upload one or more images to start.")

for uploaded_file in uploaded_files:
    st.divider()
    st.header(uploaded_file.name)
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=500)

    # Step 7: convert to tensor and run inference without gradients
    input_batch = preprocess(image).unsqueeze(0).to(device)  # [1, 3, 224, 224]
    with torch.no_grad():
        outputs = model(input_batch)

    # Step 8: softmax and top-5 predictions
    probabilities = torch.softmax(outputs[0], dim=0)
    top5_prob, top5_id = torch.topk(probabilities, 5)
    df = pd.DataFrame({
        "Label": [labels[i] for i in top5_id.tolist()],
        "Probability": top5_prob.tolist(),
    })
    st.subheader("Top-5 Predictions")
    st.dataframe(df, hide_index=True)

    # Step 9: bar chart
    st.subheader("Prediction Probabilities")
    st.bar_chart(df, x="Label", y="Probability")
    
 
