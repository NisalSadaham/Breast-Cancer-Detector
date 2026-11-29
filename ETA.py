import pandas as pd
import numpy as np

df = pd.read_csv("dataset/data.csv")

print(df.shape) #printing the shape of the data
print(df.columns) #printing the column names of the data
print(df.head()) #printing the first 5 rows of the data
df.info() #printing the information about the data
print(df.describe()) #printing the statistical summary of the data
print("No of duplicate values:", df.duplicated().sum()) #checking for duplicate values
print("No of missing values:", df.isna().sum()) #checking for missing values
print(df.info()) #printing the information about the data


