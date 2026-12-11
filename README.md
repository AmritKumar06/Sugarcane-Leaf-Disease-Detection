# Sugarcane Leaf Disease Detection Using Deep Learning and Uncertainty Estimation

An AI-based sugarcane leaf disease detection system using **MobileNetV3-Large**, Monte Carlo Dropout, Temperature Scaling, and Selective Prediction to provide disease predictions with uncertainty awareness.

## Overview

This project focuses on detecting five sugarcane leaf conditions using deep learning. Along with disease classification, it incorporates uncertainty estimation and confidence calibration to make model predictions more reliable.

The system uses MobileNetV3-Large for image classification and explores uncertainty-aware techniques to identify potentially unreliable predictions.

## Key Features

- **Disease Classification:** Identifies five sugarcane leaf classes.
- **MobileNetV3-Large:** Uses a pretrained lightweight CNN architecture.
- **Monte Carlo Dropout:** Estimates predictive uncertainty through multiple stochastic forward passes.
- **Temperature Scaling:** Improves confidence calibration.
- **Selective Prediction:** Allows uncertain predictions to be rejected.
- **Grad-CAM:** Provides visual explanations of model predictions.
- **Performance Evaluation:** Uses accuracy, precision, recall, F1-score, ECE, NLL, and Brier score.

## Dataset

The dataset contains **2,521 images** across five classes.

| Class | Images |
|---|---:|
| Healthy | 522 |
| Mosaic | 462 |
| Redrot | 518 |
| Rust | 514 |
| Yellow | 505 |
| **Total** | **2,521** |

### Dataset Split

| Split | Images |
|---|---:|
| Training | 1,764 |
| Validation | 378 |
| Testing | 379 |
| **Total** | **2,521** |

## Model Architecture

**Base Model:** MobileNetV3-Large

The pretrained MobileNetV3-Large architecture is adapted for five-class sugarcane leaf classification.

Additional techniques:

1. Monte Carlo Dropout for uncertainty estimation.
2. Temperature Scaling for probability calibration.
3. Selective Prediction for confidence-based rejection.
4. Grad-CAM for visual interpretation.

## Experimental Results

### Classification Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 86.81% |

### Uncertainty Estimation

Monte Carlo Dropout was evaluated using 10 forward passes.

| Metric | Result |
|---|---:|
| MC Dropout Accuracy | 86.28% |
| Average Confidence | 89.62% |
| Predictive Entropy | 0.2807 |
| Predictive Variance | 0.000743 |
| Mutual Information | 0.0069 |

### Confidence Calibration

| Metric | Before Calibration | After Temperature Scaling |
|---|---:|---:|
| Accuracy | 86.81% | 86.81% |
| Average Confidence | 89.95% | 87.73% |
| ECE | 0.0589 | 0.0483 |
| NLL | 0.4313 | 0.4112 |
| Brier Score | 0.2129 | 0.2103 |

**MC Dropout + Temperature Scaling:** ECE = 0.0339.

### Selective Prediction

| Metric | Result |
|---|---:|
| Test Images | 379 |
| Accepted Predictions | 341 |
| Rejected Predictions | 38 |
| Coverage | 89.97% |
| Selective Accuracy | 89.15% |
| Rejection Rate | 10.03% |

These are results from the recorded experiments on the selected dataset.

## Project Structure

```text
Crop_Disease_Detection/
│
├── dataset/
│   ├── Healthy/
│   ├── Mosaic/
│   ├── Redrot/
│   ├── Rust/
│   └── Yellow/
│
├── models/
│   └── best_model.pth
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── reliability_diagram.png
│   ├── training_accuracy.png
│   ├── mc_dropout_results.csv
│   └── experiment_comparison.csv
│
├── src/
│   └── Model training and evaluation scripts
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies Used

- **Programming:** Python
- **Deep Learning:** PyTorch, Torchvision
- **Machine Learning:** NumPy, Pandas, Scikit-learn
- **Image Processing:** OpenCV, Pillow
- **Visualization:** Matplotlib
- **Model:** MobileNetV3-Large
- **Interpretability:** Grad-CAM

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Sugarcane-Leaf-Disease-Detection.git
cd Sugarcane-Leaf-Disease-Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python app.py
```

## Limitations and Future Scope

- Evaluate the model on larger and independent field datasets.
- Improve generalization under different lighting and background conditions.
- Explore advanced uncertainty estimation methods.
- Optimize inference speed for mobile and edge devices.
- Extend the system to support additional sugarcane diseases.

## Research Contribution

This project explores the integration of deep learning-based sugarcane leaf disease classification with uncertainty estimation, confidence calibration, and selective prediction.

The objective is not only to classify diseases but also to investigate how reliable the model's predictions are.

## Author

**Amrit Kumar Behera**

B.Tech – Computer Science and Engineering

Interested in Deep Learning, Machine Learning, Computer Vision, and AI Research.

---

*This implementation reports experiments conducted on the selected dataset and should be considered a research implementation rather than a claim of exact reproduction of another study.*