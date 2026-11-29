from Data_preprocessing import X_test_scaled,X_train_scaled,X_val_scaled,y_test,y_train,y_val
from Neural_network import NeuralNetwork
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import dataset, DataLoader,TensorDataset
from sklearn.metrics import accuracy_score,recall_score,precision_score,f1_score
from sklearn.metrics import confusion_matrix
import numpy as np


#converting the data into torch tensors
y_train = y_train.to_numpy().reshape(-1, 1).copy()
y_test = y_test.to_numpy().reshape(-1, 1).copy()
y_val = y_val.to_numpy().reshape(-1, 1).copy()

y_train_tensor = torch.from_numpy(y_train).float()
y_test_tensor = torch.from_numpy(y_test).float()
y_val_tensor = torch.from_numpy(y_val).float()

#converted features into tensors Note:features are scaled
X_train_tensor = torch.from_numpy(X_train_scaled).float()
X_test_tensor = torch.from_numpy(X_test_scaled).float()
X_val_tensor = torch.from_numpy(X_val_scaled).float()


torch.manual_seed(42)  # Fix random seed so weights are reproducible
model = NeuralNetwork() # created a instance of the neural network class
optimizer  = torch.optim.Adam(model.parameters(),lr=0.001) #gradient descent optimizer to update paramaters
criterion = nn.BCEWithLogitsLoss() #loss function to calculate the loss

epochs = 60 #number of iterations for training the model

#breaking the dataset into batches
train_dataset = TensorDataset(X_train_tensor, y_train_tensor) #combines the tensors x and y into a single dataset
test_dataset = TensorDataset(X_test_tensor, y_test_tensor) #combines the tensors x and y
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

train_loader = DataLoader(train_dataset,batch_size=32, shuffle=True,num_workers=0) #creates a data loader object that can be used to train
test_loader = DataLoader(test_dataset,batch_size=32, shuffle=False,num_workers=0) #creates a data loader object that can be used to test 
val_loader = DataLoader(val_dataset,batch_size=32,shuffle=False,num_workers=0) #creates a data loader object that can be used to validate

"""best_val_loss = float("inf")
patience = 5
counter = 0
#implementing the model training

for epoch in range(epochs):
   
    val_predictions = []
    val_actuals = [] #initializing the lists to store the predictions and actual    
    running_loss = 0.0 #initializing the running loss to 0
    model.train() #swaithed to training mode
    for i, (x,y) in enumerate(train_loader):
        optimizer.zero_grad() #sets the gradients of all optimized
        y_hat = model(x) #computes the output of the model
        loss = criterion(y_hat,y)
        loss.backward() #computes the gradient of the loss backpropagate
        optimizer.step() #updates the parameters of the model
        running_loss += loss.item() * x.size(0) #calculates the running loss
    epoch_loss = running_loss / len(train_dataset)#calculates the epoch loss

    #switching to validation mode
    model.eval() #sets the model to evaluation mode
    val_running_loss = 0.0 #initial
    with torch.no_grad(): #disables gradient computation
        for i, (x,y) in enumerate(val_loader):
            val_y_hat = model(x) #computes the validation output
            val_loss = criterion(val_y_hat, y) #computes the validation loss
            val_running_loss += val_loss.item() * x.size(0) #calculates the validation loss

            val_probabilities = torch.sigmoid(val_y_hat) #compute the porbaility of the validation output
            val_batch_predictions = (val_probabilities >= 0.5).int() #tresholding the validation output

            val_predictions.extend(val_batch_predictions.cpu().numpy().flatten())#converts the tensors back to np 
            val_actuals.extend(y.cpu().numpy().flatten())

        val_epoch_loss = val_running_loss / len(val_dataset) #calculates the validation epoch loss
        accuracy = accuracy_score(val_actuals, val_predictions)
        precision = precision_score(val_actuals, val_predictions)
        recall = recall_score(val_actuals, val_predictions)
        f1 = f1_score(val_actuals, val_predictions)

        #printing training data
    print(f"Epoch [{epoch+1}/{epochs}]")
    print(f"Training Loss: {epoch_loss:.4f}")
    print(f"Validation Loss: {val_epoch_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("-" * 40)
    # Save the best model
    if val_epoch_loss < best_val_loss:
        best_val_loss = val_epoch_loss
        counter = 0
        torch.save(model.state_dict(), "breast_cancer_model.pth")
        print("Best model saved!")
    else:
        counter += 1
        if counter >= patience:
            print("Early stopping triggered!")
            break
"""


