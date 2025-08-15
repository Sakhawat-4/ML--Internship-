# ============== 0. INSTALL REQUIRED LIBRARIES ==============
# Run these commands in VS Code terminal FIRST:
# pip install pandas scikit-learn imbalanced-learn kaggle matplotlib seaborn

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_recall_curve, auc
from imblearn.pipeline import make_pipeline
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# ============== 1. KAGGLE AUTHENTICATION ==============
def setup_kaggle():
    """Ensure kaggle.json exists in the correct location"""
    kaggle_dir = os.path.join(os.path.expanduser('~'), '.kaggle')
    os.makedirs(kaggle_dir, exist_ok=True)
    
    kaggle_json = {
        "username": "sakhawathus",  # Replace with your Kaggle username
        "key": "86c0837c92c5aac181c8fa0d6f1876bf"         # Replace with your Kaggle API key
    }
    
    with open(os.path.join(kaggle_dir, 'kaggle.json'), 'w') as f:
        json.dump(kaggle_json, f)
    print("Kaggle API configured successfully")

# ============== 2. DATASET DOWNLOAD ==============
def load_data():
    """Robust data loading with multiple fallbacks"""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(
            'architsharma01/loan-approval-prediction-dataset',
            path='./data',
            unzip=True
        )
        df = pd.read_csv('./data/loan_approval_dataset.csv')
        print("Dataset loaded via Kaggle API")
        return df
    except Exception as e:
        print(f"Kaggle API failed: {e}. Trying fallback...")
        try:
            df = pd.read_csv('https://raw.githubusercontent.com/datasets-org/loan-data/main/loan_approval_dataset.csv')
            print("Dataset loaded via GitHub fallback")
            return df
        except:
            print("All download methods failed. Using local backup...")
            return pd.read_csv('loan_approval_dataset.csv')

# ============== 3. DATA PREPROCESSING ==============
def preprocess_data(df):
    """Clean and prepare data for modeling"""
    # Handle missing values
    df = df.dropna(subset=['loan_status'])
    
    # Convert target to binary
    df['loan_status'] = df['loan_status'].map({'Approved': 1, 'Rejected': 0})
    
    # Select features
    features = ['gender', 'married', 'dependents', 'education', 
               'self_employed', 'applicantincome', 'loanamount', 
               'credit_history', 'property_area']
    
    X = df[features]
    y = df['loan_status']
    
    # Label encoding for categoricals
    categoricals = ['gender', 'married', 'dependents', 'education', 
                   'self_employed', 'property_area']
    
    for col in categoricals:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
    
    return X, y

# ============== 4. MODEL TRAINING ==============
def train_model(X, y):
    """Train model with imbalanced data handling"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Pipeline with SMOTE for imbalance
    model = make_pipeline(
        StandardScaler(),
        SMOTE(random_state=42),
        RandomForestClassifier(class_weight='balanced', random_state=42)
    )
    
    model.fit(X_train, y_train)
    
    # Evaluation
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    # PR Curve
    precision, recall, _ = precision_recall_curve(y_test, model.predict_proba(X_test)[:, 1])
    plt.figure(figsize=(8,6))
    plt.plot(recall, precision)
    plt.title('Precision-Recall Curve')
    plt.show()
    
    return model

# ============== 5. PREDICTION FUNCTION ==============
def predict_loan(model, input_data):
    """Make predictions on new data"""
    input_df = pd.DataFrame([input_data])
    
    # Manual encoding to match training
    input_df['gender'] = 1 if input_data['gender'] == 'Male' else 0
    input_df['married'] = 1 if input_data['married'] == 'Yes' else 0
    input_df['education'] = 1 if input_data['education'] == 'Graduate' else 0
    input_df['self_employed'] = 1 if input_data['self_employed'] == 'Yes' else 0
    input_df['property_area'] = {'Urban': 2, 'Semiurban': 1, 'Rural': 0}[input_data['property_area']]
    
    # Ensure same column order as training
    input_df = input_df[['gender', 'married', 'dependents', 'education',
                        'self_employed', 'applicantincome', 'loanamount',
                        'credit_history', 'property_area']]
    
    proba = model.predict_proba(input_df)[0][1]
    return 'Approved' if proba > 0.5 else 'Rejected', round(proba, 2)

# ============== 6. MAIN EXECUTION ==============
if __name__ == "__main__":
    # Setup Kaggle (uncomment if first run)
    # setup_kaggle()  
    
    # Load data
    df = load_data()
    
    # Preprocess
    X, y = preprocess_data(df)
    
    # Train model
    model = train_model(X, y)
    
    # Example prediction
    example_app = {
        'gender': 'Male',
        'married': 'Yes',
        'dependents': '1',
        'education': 'Graduate',
        'self_employed': 'No',
        'applicantincome': 4583,
        'loanamount': 128,
        'credit_history': 1,
        'property_area': 'Urban'
    }
    
    decision, probability = predict_loan(model, example_app)
    print(f"\nPrediction: {decision} (Confidence: {probability})")