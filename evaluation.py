from Neural_network import NeuralNetwork
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score,recall_score,precision_score,f1_score,confusion_matrix
from model_training import test_loader,test_dataset
criterion = nn.BCEWithLogitsLoss() #loss function to calculate the loss

model = NeuralNetwork() #creating an instance of the neural network
model.load_state_dict(torch.load("breast_cancer_model.pth")) #loading the model state dictionary
model.eval()
with torch.no_grad():
    test_predictions = []
    test_actuals = []
    test_running_loss = 0.0

    for i, (x, y) in enumerate(test_loader):
        test_y_hat = model(x)
        test_loss = criterion(test_y_hat, y)
        test_running_loss += test_loss.item() * x.size(0)

        test_probabilities = torch.sigmoid(test_y_hat)
        test_batch_predictions = (test_probabilities >= 0.5).int()

        test_predictions.extend(test_batch_predictions.cpu().numpy().flatten())
        test_actuals.extend(y.cpu().numpy().flatten())

    test_epoch_loss = test_running_loss / len(test_dataset)
    accuracy = accuracy_score(test_actuals, test_predictions)
    precision = precision_score(test_actuals, test_predictions)
    recall = recall_score(test_actuals, test_predictions)
    f1 = f1_score(test_actuals, test_predictions)
    print(f"Testing Loss: {test_epoch_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Confusion Matrix:")
    print(confusion_matrix(y_pred=test_predictions,y_true=test_actuals))
    print("-" * 40)


