import torch
import joblib
from Neural_network import NeuralNetwork
from Data_preprocessing import X_test

import torch
import joblib
from Neural_network import NeuralNetwork
from Data_preprocessing import X_test

# Load the trained model
model = NeuralNetwork()
model.load_state_dict(torch.load("breast_cancer_model.pth", map_location="cpu"))
model.eval()

# Load the fitted scaler
scaler = joblib.load("scaler.pkl")

# Temporary sample for testing
sample = X_test.iloc[[0]]

# Scale the input
sample_scaled = scaler.transform(sample)

# Convert to PyTorch tensor
sample_tensor = torch.from_numpy(sample_scaled).float()

# Make prediction
with torch.no_grad():
    output = model(sample_tensor)
    probability = torch.sigmoid(output)
    prediction = (probability >= 0.5).int()

# Display results
print("Prediction:", "Malignant" if prediction.item() == 1 else "Benign")
print(f"Malignant probability: {probability.item():.4%}")

