import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import pandas as pd
import requests

# ---------------------------------------------------------
# Step 1: Configure Streamlit page title and layout
# ---------------------------------------------------------
st.set_page_config(
    page_title="CPU Image Classification (ResNet-18)",
    page_icon="🖼️",
    layout="centered"
)

st.title("Simple Image Classification Web App")
st.write("Using **PyTorch ResNet-18 (Pretrained on ImageNet, CPU-only)** + **Streamlit**")

# ---------------------------------------------------------
# Step 3: Configure application to run only on CPU
# ---------------------------------------------------------
device = torch.device("cpu")

# ---------------------------------------------------------
# Utility: Load ImageNet class labels (cached)
# ---------------------------------------------------------
@st.cache_data
def load_imagenet_labels():
    """
    Download ImageNet 1,000 class labels once and cache them.
    """
    url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.text.strip().split("\n")

# ---------------------------------------------------------
# Step 4 & Step 5: Load pre-trained ResNet18 model in eval
#                  mode & get recommended weight transforms
# ---------------------------------------------------------
@st.cache_resource
def load_model_and_transforms():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    preprocess = weights.transforms()
    return model, preprocess

labels = load_imagenet_labels()
model, preprocess = load_model_and_transforms()

# ---------------------------------------------------------
# Step 6: User interface to upload an image file (JPG/PNG)
# ---------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload an image (JPG, JPEG, or PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Open and display the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # ---------------------------------------------------------
    # Step 7: Convert image to tensor and perform CPU inference
    #         without gradient computation
    # ---------------------------------------------------------
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(device)  # Shape: [1, 3, 224, 224]

    with torch.no_grad():
        outputs = model(input_batch)
        # Step 8: Apply softmax function to get class probabilities
        probabilities = F.softmax(outputs[0], dim=0)

    # Retrieve Top-5 predicted classes and probabilities
    top5_prob, top5_catid = torch.topk(probabilities, 5)

    results_df = pd.DataFrame({
        "Label": [labels[idx] for idx in top5_catid],
        "Probability": [float(p) for p in top5_prob]
    })

    # Display Top-5 predictions as text and table
    st.subheader("Top-5 Predicted Classes")
    for i in range(top5_prob.size(0)):
        st.write(
            f"**{i + 1}. {labels[top5_catid[i]]}** — "
            f"Probability: `{top5_prob[i].item():.4f}` ({top5_prob[i].item() * 100:.2f}%)"
        )

    st.dataframe(
        results_df.style.format({"Probability": "{:.4f}"}),
        use_container_width=True
    )

    # ---------------------------------------------------------
    # Step 9: Visualize prediction probabilities using a bar chart
    # ---------------------------------------------------------
    st.subheader("Prediction Probabilities Bar Chart")
    st.bar_chart(results_df.set_index("Label")["Probability"])

else:
    st.info("Please upload a JPG or PNG image above to start classification.")