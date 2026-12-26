# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Download the dataset from Kaggle
!wget -q https://github.com/stedy/Machine-Learning-with-R-datasets/raw/master/insurance.csv

# Load dataset (Download from: https://www.kaggle.com/datasets/mirichoi0218/insurance)
df = pd.read_csv("insurance.csv")
print(df)

# Display first few rows
print(df.head())

#EDA
# Basic info
print(df.info())

# Summary statistics
print(df.describe())

# Check for null values
print(df.isnull().sum())

# Correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="YlGnBu")
plt.title("Correlation Heatmap")
plt.show()

#DATA VISUALIZATION
# Distribution of charges
plt.figure(figsize=(7,5))
sns.histplot(df['charges'], kde=True)
plt.title('Distribution of Insurance Charges')
plt.show()

# Charges vs Smoking
plt.figure(figsize=(7,5))
sns.boxplot(x='smoker', y='charges', data=df)
plt.title('Charges vs Smoker')
plt.show()

# Charges vs BMI
plt.figure(figsize=(7,5))
sns.scatterplot(x='bmi', y='charges', hue='smoker', data=df)
plt.title('Charges vs BMI (Colored by Smoking)')
plt.show()

# One-hot encoding for categorical columns
df_encoded = pd.get_dummies(df, drop_first=True)

print(df_encoded.head())

#split Data into Features and Target
X = df_encoded.drop('charges', axis=1)
y = df_encoded['charges']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

#Train Linear Regression Model
# Initialize model
lr = LinearRegression()

# Train model
lr.fit(X_train, y_train)

# Coefficients
print("Intercept:", lr.intercept_)
print("Coefficients:", lr.coef_)

#Make predictions

# Predict on test set
y_pred = lr.predict(X_test)

# Display few predictions
result = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print(result.head())

#EVALUATE MODEL PERFORMANCE
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error (MAE):", mae)
print("Root Mean Squared Error (RMSE):", rmse)
print("R² Score:", r2)

#Visualise Actual Vs Predicted
plt.figure(figsize=(7,5))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.7, color="teal")
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Medical Costs")
plt.show()