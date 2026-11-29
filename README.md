# Breast Cancer Detector

A binary classification project that uses a Feedforward Neural Network built with PyTorch to classify breast cancer tumors as **Benign** or **Malignant** using the Breast Cancer Wisconsin Diagnostic Dataset.

## Project Overview

This project explores how neural networks can be used for binary classification. It takes 30 numerical features extracted from breast cancer cell nuclei and predicts whether a tumor is benign or malignant.

The project covers the complete machine learning workflow, including data exploration, preprocessing, feature scaling, model training, evaluation, and prediction.

## Dataset

- **Dataset:** Breast Cancer Wisconsin Diagnostic Dataset
- **Source:** [Kaggle - Breast Cancer Wisconsin Diagnostic Data Set](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
- **Total samples:** 569
- **Input features:** 30 numerical features
- **Target:** Diagnosis

Target encoding:
- `0` - Benign
- `1` - Malignant

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- Joblib

## Model Architecture

A Feedforward Neural Network (Multi-Layer Perceptron) was implemented using PyTorch.

| Layer | Configuration |
|---|---|
| Input layer | 30 features |
| Hidden layer 1 | 16 neurons + ReLU |
| Hidden layer 2 | 8 neurons + ReLU |
| Output layer | 1 neuron (logit) |

### Training Configuration

- Loss function: `BCEWithLogitsLoss`
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 32
- Early stopping: Patience of 5 epochs
- Feature scaling: StandardScaler

The dataset was split into training, validation, and testing sets using a 70:15:15 ratio.

## Model Evaluation

The trained model achieved the following results on the held-out test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 98.84% |
| Precision | 100.00% |
| Recall | 96.88% |
| F1-score | 98.41% |
| Test Loss | 0.0389 |

### Confusion Matrix

```text
                 Predicted
                 Benign  Malignant

Actual Benign       54       0
Actual Malignant     1      31
```

The model correctly classified 54 benign and 31 malignant samples, with one malignant sample incorrectly classified as benign.

## Project Structure

```text
Breast_cancer_detector/
│
├── dataset/
│   └── data.csv
│
├── Data_exploration.py
├── Data_preprocessing.py
├── Neural_network.py
├── model_training.py
├── evaluation.py
├── prediction.py
│
├── breast_cancer_model.pth
├── scaler.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Running the Project

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Breast_cancer_detector
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

Run the Python files in the following order:

1. `Data_exploration.py`
2. `Data_preprocessing.py`
3. `model_training.py`
4. `evaluation.py`
5. `prediction.py`

The prediction script currently uses a sample from the test dataset.

## Future Improvements

- Develop a user-friendly interface for predictions.
- Support new input samples without depending on the test dataset.
- Experiment with different neural network architectures and hyperparameters.
- Further investigate model generalisation.

## Disclaimer

This project is developed for educational purposes only. Its predictions are not intended for medical diagnosis or clinical decision-making.

## Author

Developed as part of my journey in learning Artificial Intelligence and Machine Learning.