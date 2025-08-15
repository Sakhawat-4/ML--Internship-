# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create sample dataset
data = {
    "Hours": [1, 2, 3, 4.5, 5.5, 1.5, 3.5, 2.5, 6.1, 7.4, 4.8, 3.3, 8.9, 2.7, 6.9, 7.8, 5.3, 9.2, 4.5, 1.9],
    "Scores": [20, 35, 50, 60, 70, 25, 53, 40, 75, 88, 63, 51, 95, 48, 85, 91, 72, 98, 64, 30]
}
df = pd.DataFrame(data)

# View basic info
print("First 5 rows of dataset:")
print(df.head())

# Basic Visualization
plt.figure(figsize=(8,5))
plt.scatter(df['Hours'], df['Scores'], color='blue')
plt.title('Study Hours vs Exam Score')
plt.xlabel('Hours Studied')
plt.ylabel('Score')
plt.grid(True)
plt.show()

# Split into features and target
X = df[['Hours']]  # 2D array for scikit-learn
y = df['Scores']

# Split into training and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict test set
y_pred = model.predict(X_test)

# Compare predictions
result_df = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred})
print("\nComparison of Actual vs Predicted Scores:")
print(result_df)

# Visualization of Prediction
plt.figure(figsize=(8,5))
plt.scatter(X_test, y_test, color='green', label='Actual')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted')
plt.title('Actual vs Predicted Scores')
plt.xlabel('Hours Studied')
plt.ylabel('Score')
plt.legend()
plt.grid(True)
plt.show()

# Evaluation Metrics
print("\nModel Evaluation:")
print("Mean Absolute Error (MAE):", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("Root Mean Squared Error (RMSE):", mean_squared_error(y_test, y_pred, squared=False))
print("R² Score:", r2_score(y_test, y_pred))
