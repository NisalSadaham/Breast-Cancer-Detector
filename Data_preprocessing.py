import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

df = pd.read_csv("dataset/data.csv")

cleaned_df = df.drop(columns=["id","Unnamed: 32"])

#print(cleaned_df.shape) #printing the shape of the data

cleaned_df["diagnosis"] = np.where(cleaned_df["diagnosis"] =="B",0,1) #converting the diagnosis column to binary values

y = cleaned_df["diagnosis"] #separating the target column
X = cleaned_df.drop(columns=["diagnosis"]) #separating the feature columns

#print("y_shape:",y.shape) #printing the shape of the target column
#print("X_shape:",X.shape) #printing the shape of features

#splitting the data into 70% for training and 30% for testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)
#splitting the data into 15%,for validation and 15% for testing

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

#print("Training:", X_train.shape, y_train.shape)
#print("Validation:", X_val.shape, y_val.shape)
#print("Testing:", X_test.shape, y_test.shape)
#feature scaling
# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_val_scaled = scaler.transform(X_val)

X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, "scaler.pkl")

