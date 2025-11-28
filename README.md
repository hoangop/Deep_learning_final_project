# Automated Fruit Quality Inspection for Sena Grocery Platform

## 📌 Project Overview
**Sena**, a leading online grocery platform, faces a critical challenge in ensuring consistent fruit quality (Fresh vs. Rotten) to maintain customer trust. Manual inspection is slow and inconsistent. This project builds an automated **Computer Vision** system to classify fruits, aiming to deploy a lightweight, high-accuracy model to edge devices for real-time quality sorting.

*   **Task**: Multi-class Image Classification (Mapped to Binary Decision: Fresh vs. Rotten).
*   **Goal**: Deploy a model to reduce labor costs and food waste.
*   **Context**: Deep Learning Final Project (CU Boulder).

## 📂 Datasets
The project utilizes two datasets to ensure model robustness:

1.  **Primary Training Data**: [Kaggle: Fruits - Fresh and Rotten for Classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification/data)
    *   ~13.6k images.
    *   6 Classes: `freshapples`, `freshbanana`, `freshoranges`, `rottenapples`, `rottenbanana`, `rottenoranges`.
2.  **Robustness Testing Data**: [FruitNet-Indian Fruits Dataset with Quality](https://www.kaggle.com/datasets/shashwatwork/fruitnet-indian-fruits-dataset-with-quality/data)
    *   Used to test model performance on unseen real-world data (Domain Shift analysis).

## 🧠 Methodology & Models
We adopted a **Transfer Learning** approach to achieve high accuracy with limited data.

### Models Compared
1.  **ResNet50**: A deep, high-capacity network (Benchmark).
2.  **MobileNetV2**: A lightweight, efficiency-focused network (Target for edge deployment).

### Training Strategy
*   **Preprocessing**: Data augmentation (rotation, zoom, shifts) and model-specific preprocessing (Zero-centering / Scaling).
*   **Fine-Tuning**: Unfreezing top layers (30-40 layers) with a low learning rate ($1e-4$).
*   **Regularization**: Dropout (0.5) and BatchNormalization.
*   **Optimization**: Adam optimizer, EarlyStopping, and ReduceLROnPlateau.

## 📊 Key Results

### 1. Initial Performance (Primary Dataset)
Both **ResNet50** and **MobileNetV2** achieved **~100% Accuracy** on the test split of the primary Kaggle dataset.

### 2. The Domain Shift Challenge
When tested on the external "FruitNet" dataset, accuracy for both models dropped significantly to **~66%**. This highlighted a lack of generalization to new lighting conditions and fruit varieties.

### 3. Deep Domain Adaptation
To resolve the domain shift, we applied **Deep Fine-Tuning** on MobileNetV2:
*   **Strategy**: Unfreezing the last 50 layers.
*   **Training**: Used a small subset (20%) of the new data with a micro-learning rate ($10^{-5}$).
*   **Outcome**: Accuracy rebounded from **66% → ~93%**.

## 🏆 Conclusion & Recommendation
**MobileNetV2** is the recommended model for Sena's production environment.

| Feature | ResNet50 | MobileNetV2 (Winner) |
| :--- | :--- | :--- |
| **Model Size** | ~227 MB | **~27 MB** (8x smaller) |
| **Inference Speed** | Slower | **Fast** (Real-time ready) |
| **Accuracy (Tuned)** | ~93% | **~93%** |

It offers the best balance between performance and resource efficiency, making it suitable for edge devices (e.g., smart cameras).

## 🛠 Dependencies
*   Python 3.x
*   TensorFlow / Keras
*   OpenCV (`cv2`)
*   Matplotlib & Seaborn
*   Pandas & NumPy
*   Scikit-learn

## 🚀 How to Run
1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install tensorflow opencv-python matplotlib seaborn pandas scikit-learn
    ```
3.  Open the notebook `notebook/cnn-fruits-clasification.ipynb`.
4.  Ensure the datasets are downloaded and paths in the notebook match your local directory structure.
5.  Run all cells to train models and view analysis.

