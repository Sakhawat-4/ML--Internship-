import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import urllib.request
import os
import warnings
warnings.filterwarnings('ignore')

def download_dataset():
    """
    Try multiple sources to download the Walmart dataset
    Returns the loaded DataFrame if successful
    """
    # List of alternative dataset sources
    sources = [
        "https://raw.githubusercontent.com/marcopeix/time-series-forecasting/master/data/walmart_sales.csv",
        "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2019/2019-02-05/weekly_sales.csv",
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/walmart_sales.csv"
    ]
    
    # Try each source until one works
    for i, url in enumerate(sources):
        try:
            save_path = os.path.join('data', f'walmart_sales_{i}.csv')
            os.makedirs('data', exist_ok=True)
            
            print(f"Attempting to download from: {url}")
            urllib.request.urlretrieve(url, save_path)
            print(f"Successfully downloaded from source {i+1}")
            
            # Try to load the data
            df = pd.read_csv(save_path)
            if not df.empty:
                return df
            
        except Exception as e:
            print(f"Failed to download from source {i+1}: {str(e)}")
            continue
    
    # If all downloads fail, use a fallback method
    print("\nAll download attempts failed. Using built-in sample data...")
    return create_sample_data()

def create_sample_data():
    """Create a small sample dataset if downloads fail"""
    print("Creating sample dataset for demonstration purposes")
    data = {
        'Store': [1, 1, 1, 2, 2, 2],
        'Date': ['2010-02-05', '2010-02-12', '2010-02-19', '2010-02-05', '2010-02-12', '2010-02-19'],
        'Weekly_Sales': [1643690, 1641957, 1611968, 2197990, 2153323, 2115041],
        'Holiday_Flag': [1, 0, 0, 1, 0, 0],
        'Temperature': [42.31, 38.51, 39.93, 42.31, 38.51, 39.93],
        'Fuel_Price': [2.572, 2.548, 2.514, 2.572, 2.548, 2.514],
        'CPI': [211.096, 211.242, 211.289, 211.096, 211.242, 211.289],
        'Unemployment': [8.106, 8.106, 8.106, 8.106, 8.106, 8.106]
    }
    return pd.DataFrame(data)

# Load the data
print("=== Loading Dataset ===")
df = download_dataset()

# Data Preparation
print("\n=== Preparing Data ===")
df['Date'] = pd.to_datetime(df['Date'])
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['DayOfWeek'] = df['Date'].dt.dayofweek
df['WeekOfYear'] = df['Date'].dt.isocalendar().week

# Create lag features
df['Weekly_Sales_Lag1'] = df.groupby('Store')['Weekly_Sales'].shift(1)
df.dropna(inplace=True)

# Show basic info
print("\n=== Dataset Info ===")
print(f"Rows: {len(df)}, Columns: {len(df.columns)}")
print("\nFirst 3 rows:")
print(df.head(3))

# Visualization
print("\n=== Creating Visualizations ===")
plt.figure(figsize=(12, 6))
df.groupby('Date')['Weekly_Sales'].sum().plot(title='Total Weekly Sales Over Time')
plt.ylabel('Sales ($)')
plt.xlabel('Date')
plt.grid(True)
plt.tight_layout()
plt.show()

# Modeling
print("\n=== Building Models ===")
features = ['Store', 'Holiday_Flag', 'Temperature', 'Fuel_Price', 
            'CPI', 'Unemployment', 'Year', 'Month', 'Day', 
            'DayOfWeek', 'WeekOfYear', 'Weekly_Sales_Lag1']
target = 'Weekly_Sales'

X = df[features]
y = df[target]

# Simple train-test split (for demonstration)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest
print("\nTraining Random Forest model...")
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)
y_pred = rf.predict(X_test_scaled)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"\nRandom Forest Performance:")
print(f"MSE: {mse:.2f}")
print(f"MAE: {mae:.2f}")

# Plot feature importance
plt.figure(figsize=(10, 6))
pd.Series(rf.feature_importances_, index=features).sort_values().plot.barh()
plt.title('Feature Importance')
plt.tight_layout()
plt.show()

print("\n=== Analysis Complete ===")