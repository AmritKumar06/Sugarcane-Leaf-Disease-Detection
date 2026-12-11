
import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from src.model import build_model, DEVICE


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Sugarcane Disease Detection",
    page_icon="🌱",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "models" / "best_model.pth"

THRESHOLD_PATH = (
    PROJECT_DIR / "outputs" / "decision_threshold.json"
)

CLASSES = [
    "Healthy",
    "Mosaic",
    "Redrot",
    "Rust",
    "Yellow"
]

NUM_PASSES = 10
IMAGE_SIZE = 224


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = build_model()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# 3. LOAD CONFIDENCE THRESHOLD
# ============================================================

def load_threshold():

    with open(THRESHOLD_PATH, "r") as file:

        threshold_data = json.load(file)

    return float(
        threshold_data[0]["confidence_threshold"]
    )


# ============================================================
# 4. IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 5. MONTE CARLO DROPOUT
# ============================================================

def enable_mc_dropout(model):

    # Keep the complete model in evaluation mode
    model.eval()

    # Activate only dropout layers
    for module in model.modules():

        if isinstance(module, nn.Dropout):
            module.train()


def predict_image(model, image):

    image_tensor = transform(image).unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    predictions = []

    try:

        enable_mc_dropout(model)

        with torch.no_grad():

            for _ in range(NUM_PASSES):

                outputs = model(image_tensor)

                probabilities = torch.softmax(
                    outputs,
                    dim=1
                )

                predictions.append(probabilities)

        # Shape: [passes, batch, classes]
        predictions = torch.stack(predictions)

        # Mean predictive probability
        mean_probabilities = predictions.mean(dim=0)

        # Predictive variance
        predictive_variance = predictions.var(
            dim=0,
            unbiased=False
        ).mean(dim=1)

        # Predictive entropy
        predictive_entropy = -torch.sum(
            mean_probabilities *
            torch.log(
                mean_probabilities.clamp(min=1e-10)
            ),
            dim=1
        )

        # Expected entropy
        pass_entropies = -torch.sum(
            predictions *
            torch.log(
                predictions.clamp(min=1e-10)
            ),
            dim=2
        )

        expected_entropy = pass_entropies.mean(dim=0)

        # Mutual information
        mutual_information = (
            predictive_entropy - expected_entropy
        ).clamp(min=0)

        # Final prediction
        confidence, predicted_index = (
            mean_probabilities.max(dim=1)
        )

        predicted_index = predicted_index.item()
        confidence = confidence.item()

        return {

            "class": CLASSES[predicted_index],

            "class_index": predicted_index,

            "confidence": confidence,

            "probabilities": (
                mean_probabilities.squeeze(0)
                .cpu()
                .numpy()
            ),

            "entropy": predictive_entropy.item(),

            "variance": predictive_variance.item(),

            "mutual_information": (
                mutual_information.item()
            )
        }

    finally:

        # Restore normal evaluation mode
        model.eval()


# ============================================================
# 6. GRAD-CAM IMPLEMENTATION - FIXED
# ============================================================

def generate_gradcam(model, image, target_class):

    model.eval()

    # Preprocess image
    image_tensor = transform(image).unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    # IMPORTANT FIX:
    # Enable gradients for the input image.
    # This allows gradient calculation even though
    # the feature extractor parameters are frozen.
    image_tensor.requires_grad_(True)

    activations = []

    # Select final convolutional feature block
    target_layer = model.features[-1]

    # Hook to capture feature maps
    def forward_hook(module, inputs, output):

        activations.append(output)

    hook = target_layer.register_forward_hook(
        forward_hook
    )

    try:

        model.zero_grad(set_to_none=True)

        # Enable gradient calculation
        with torch.enable_grad():

            logits = model(image_tensor)

            # Score for the predicted class
            score = logits[0, target_class]

            # Calculate gradients with respect to feature maps
            gradients = torch.autograd.grad(
                outputs=score,
                inputs=activations[0],
                retain_graph=False,
                create_graph=False
            )[0]

        # Extract feature maps
        feature_maps = activations[0].detach()

        # Average gradients spatially
        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        # Weighted combination of feature maps
        cam = torch.sum(
            weights * feature_maps,
            dim=1,
            keepdim=True
        )

        # Keep positive contributions
        cam = F.relu(cam)

        # Resize heatmap
        cam = F.interpolate(
            cam,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize heatmap
        cam = cam - cam.min()

        cam = cam / (cam.max() + 1e-8)

        # Convert heatmap to RGB
        heatmap = plt.get_cmap("jet")(cam)[..., :3]

        heatmap = (
            heatmap * 255
        ).astype(np.uint8)

        # Prepare original image
        original = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        original = np.array(
            original
        ).astype(np.float32)

        # Overlay heatmap on original image
        overlay = (
            0.6 * original +
            0.4 * heatmap.astype(np.float32)
        )

        overlay = np.clip(
            overlay,
            0,
            255
        ).astype(np.uint8)

        return overlay

    finally:

        hook.remove()

        model.zero_grad(set_to_none=True)

        model.eval()


# ============================================================
# 7. LOAD APPLICATION RESOURCES
# ============================================================

try:

    model = load_model()

    CONFIDENCE_THRESHOLD = load_threshold()

except Exception as error:

    st.error(
        f"Unable to load model or threshold: {error}"
    )

    st.stop()


# ============================================================
# 8. APPLICATION HEADER
# ============================================================

st.title("🌱 Sugarcane Leaf Disease Detection")

st.subheader(
    "AI-Based Crop Disease Detection with Uncertainty Estimation"
)

st.write(
    """
    This research prototype uses MobileNetV3-Large for
    disease classification, Monte Carlo Dropout for
    uncertainty estimation and Grad-CAM for visual
    explanation.
    """
)

st.info(
    f"Confidence threshold: {CONFIDENCE_THRESHOLD:.2f} | "
    f"MC Dropout passes: {NUM_PASSES}"
)

st.divider()


# ============================================================
# 9. IMAGE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload a Sugarcane Leaf Image",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear image of a sugarcane leaf."
)


# ============================================================
# 10. DISPLAY PREDICTION RESULTS
# ============================================================

if uploaded_file is not None:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        with st.spinner(
            "Analyzing sugarcane leaf image..."
        ):

            result = predict_image(
                model,
                image
            )

        col1, col2 = st.columns(2)

        # ------------------------------
        # Original image
        # ------------------------------

        with col1:

            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

        # ------------------------------
        # Prediction results
        # ------------------------------

        with col2:

            st.subheader("Prediction Results")

            st.markdown(
                f"### Predicted Disease: {result['class']}"
            )

            st.metric(
                "Mean Prediction Confidence",
                f"{result['confidence'] * 100:.2f}%"
            )

            st.metric(
                "Predictive Entropy",
                f"{result['entropy']:.4f}"
            )

            st.metric(
                "Predictive Variance",
                f"{result['variance']:.6f}"
            )

            st.metric(
                "Mutual Information",
                f"{result['mutual_information']:.4f}"
            )

            # Selective prediction decision
            if (
                result["confidence"]
                >= CONFIDENCE_THRESHOLD
            ):

                st.success(
                    "Reliable Prediction — "
                    "Confidence threshold satisfied."
                )

            else:

                st.warning(
                    "Uncertain Prediction — "
                    "Manual verification recommended."
                )

        # ====================================================
        # 11. DISEASE PROBABILITY DISTRIBUTION
        # ====================================================

        st.divider()

        st.subheader(
            "Disease Probability Distribution"
        )

        probability_data = {

            "Disease": CLASSES,

            "Probability (%)": (
                result["probabilities"] * 100
            )
        }

        st.bar_chart(
            probability_data,
            x="Disease",
            y="Probability (%)"
        )

        # ====================================================
        # 12. GRAD-CAM VISUALIZATION
        # ====================================================

        st.divider()

        st.subheader(
            "Explainable AI — Grad-CAM"
        )

        st.write(
            """
            Grad-CAM highlights image regions that
            contributed to the selected class score.
            """
        )

        show_gradcam = st.checkbox(
            "Generate Grad-CAM Heatmap"
        )

        if show_gradcam:

            with st.spinner(
                "Generating Grad-CAM visualization..."
            ):

                heatmap_image = generate_gradcam(
                    model,
                    image,
                    result["class_index"]
                )

            col3, col4 = st.columns(2)

            with col3:

                st.image(
                    image.resize(
                        (IMAGE_SIZE, IMAGE_SIZE)
                    ),
                    caption="Original Leaf Image",
                    use_container_width=True
                )

            with col4:

                st.image(
                    heatmap_image,
                    caption="Grad-CAM Heatmap Overlay",
                    use_container_width=True
                )

            st.caption(
                """
                Red and yellow regions indicate stronger
                positive contributions to the selected
                class score. This visualization is an
                explanation of the model, not proof of
                disease location.
                """
            )

        # ====================================================
        # 13. MODEL INFORMATION
        # ====================================================

        st.divider()

        st.subheader("Model Information")

        st.write(
            f"""
            - Architecture: MobileNetV3-Large
            - Number of classes: {len(CLASSES)}
            - Prediction method: Monte Carlo Dropout
            - Inference passes: {NUM_PASSES}
            - Confidence threshold: {CONFIDENCE_THRESHOLD:.2f}
            - Execution device: {DEVICE}
            """
        )

        st.warning(
            """
            Research prototype only. Predictions should be
            verified by an agricultural expert. This model
            is trained for five sugarcane leaf classes and
            is not validated as a general plant-image or
            out-of-distribution detector.
            """
        )

    except Exception as error:

        st.error(
            f"An error occurred while processing the image: {error}"
        )

else:

    st.warning(
        "Please upload a sugarcane leaf image to begin."
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "Research Prototype | MobileNetV3-Large | "
    "Monte Carlo Dropout | Temperature Scaling | Grad-CAM"
)
