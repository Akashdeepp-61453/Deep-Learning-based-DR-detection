# Deep-Learning-based-DR-detection
# Diabetic Retinopathy Detection Using Deep Learning

## 1. Project Overview

This project focuses on the automated detection and severity classification of **Diabetic Retinopathy (DR)** using retinal fundus images and Deep Learning.

The objective is to build and compare multiple Convolutional Neural Network (CNN) architectures, apply transfer learning, address class imbalance, and explore ensemble learning and Explainable AI techniques.

The models classify retinal images into five severity levels.

| Grade | Classification |
|---|---|
| 0 | No Diabetic Retinopathy |
| 1 | Mild DR |
| 2 | Moderate DR |
| 3 | Severe DR |
| 4 | Proliferative DR |

## 2. Dataset

- Dataset: Diabetic Retinopathy Detection
- Source: Kaggle
- Dataset used: 15,000-image subset
- Task: Five-class image classification
- Input: Retinal fundus photographs
- Image resolution: 256 × 256

## 3. Image Preprocessing

The following preprocessing techniques are used to improve image quality and prepare the retinal images for training:

- Image resizing to 256 × 256.
- Retinal image cropping to focus on the relevant retinal region.
- Ben Graham image enhancement technique.
- Image normalization.
- Conversion of images into PyTorch tensors.
- Training, validation, and test data preparation.

## 4. Deep Learning Architectures

The project explores different CNN architectures to compare their feature extraction and classification capabilities.

### Custom CNN
A custom convolutional neural network designed for retinal image classification.

### ResNet18
A pretrained residual network using skip connections to improve feature learning and support deeper architectures.

### EfficientNet-B0
A pretrained architecture that uses compound scaling to balance network depth, width, and image resolution.

### DenseNet121
A densely connected convolutional network that encourages feature reuse and improves information flow between layers.

### ConvNeXt-Tiny
A modern CNN architecture based on design improvements inspired by vision transformers.

**Classification head:** The five-class models use a classification output layer with five neurons. Dropout is used in the pretrained model heads to help reduce overfitting.

## 5. Transfer Learning

Pretrained ImageNet weights are used for the transfer-learning architectures.

The original classification layers are replaced with five-class output layers to adapt the models to diabetic retinopathy classification.

Architectures explored include:

- ResNet18
- EfficientNet-B0
- DenseNet121
- ConvNeXt-Tiny

## 6. Training Configuration and Hyperparameters

The following configuration was used in the five-class classification experiments.

| Hyperparameter | Setting |
|---|---|
| Framework | PyTorch |
| Optimizer | AdamW |
| Learning rate | 0.0001 (1e-4) |
| Batch size | 128 |
| Maximum epochs | 15 |
| Dropout | 0.3 in pretrained classification heads |
| Loss function | Weighted Cross Entropy Loss |
| Learning-rate scheduler | ReduceLROnPlateau |
| Early stopping | Enabled |
| Early stopping patience | 5 |
| Mixed precision | Enabled for GPU training |

### Optimizer: AdamW

AdamW is used to optimize model parameters while applying decoupled weight decay.

### Loss Function: Weighted Cross Entropy

Class-weighted Cross Entropy Loss is used to address the imbalance between the five DR severity classes.

Class weights are calculated from the training-set class frequencies using:

\[
w_c = \sqrt{\frac{N}{5n_c}}
\]

Where:

- \(N\) = Total number of training samples.
- \(n_c\) = Number of samples belonging to class \(c\).
- \(5\) = Number of severity classes.

### Learning Rate Scheduler

ReduceLROnPlateau is used to reduce the learning rate when validation performance stops improving.

### Early Stopping

Early stopping is used to prevent unnecessary training and reduce overfitting. The best model checkpoint is selected using validation Macro F1-Score.

## 7. Ensemble Learning

Ensemble learning combines predictions from multiple trained models to improve classification robustness.

The project explores combining predictions from different CNN architectures.

Potential ensemble strategies include:

- Soft Voting: Averaging class probabilities from multiple models.
- Hard Voting: Selecting the most frequently predicted class.
- Weighted Soft Voting: Assigning different weights to models based on validation performance.

The final ensemble strategy and model weights should be documented according to the implementation used.

## 8. Explainable AI – Grad-CAM

**Gradient-weighted Class Activation Mapping (Grad-CAM)** is used to interpret model predictions visually.

Grad-CAM generates heatmaps that highlight the image regions contributing most strongly to a model's prediction.

It helps investigate whether the models focus on relevant retinal structures and lesion-related regions.

Applications:

- Visualizing important retinal regions.
- Understanding model predictions.
- Comparing attention patterns across architectures.
- Improving model interpretability.

## 9. Test-Time Augmentation (TTA)

Test-Time Augmentation is explored to evaluate whether predictions become more robust when multiple transformed versions of an image are considered.

The four-view evaluation approach uses:

1. Original image.
2. Horizontal flip.
3. Vertical flip.
4. Horizontal and vertical flip.

The resulting predictions are averaged before selecting the final class.

## 10. Model Evaluation

The models are evaluated using multiple classification metrics:

- Accuracy
- Precision
- Recall
- Macro F1-Score
- Quadratic Weighted Kappa
- Confusion Matrix
- Classification Report

**Macro F1-Score** is particularly important because it gives equal importance to all five severity classes, including minority classes.

## 11. Technologies and Libraries

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab
- Kaggle

## 12. Project Goals

- Compare different CNN architectures for DR classification.
- Investigate transfer learning for retinal image analysis.
- Address class imbalance using weighted loss functions.
- Explore ensemble learning to improve classification performance.
- Apply Grad-CAM for model interpretability.
- Evaluate performance across all five severity grades.

## 13. Disclaimer

This project is developed for educational and research purposes. It is not a clinically validated diagnostic system and should not be used as a substitute for professional medical diagnosis.
