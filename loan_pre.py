import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# Load dataset directly from GitHub
url = "https://raw.githubusercontent.com/datasets-org/loan-data/main/loan_approval_dataset.csv"
df = pd.read_csv(url)

# Quick preprocessing
df = df.dropna()
df['loan_status'] = df['loan_status'].map({'Approved':1, 'Rejected':0})

# Plot dataset stats
plt.figure(figsize=(10,4))
df['loan_status'].value_counts().plot(kind='bar', color=['green','red'])
plt.title("Loan Approval Distribution")
plt.xticks([0,1], ['Approved', 'Rejected'], rotation=0)
plt.show()

# Train a simple model
X = df[['applicantincome', 'loanamount', 'credit_history']]
y = df['loan_status']
model = RandomForestClassifier().fit(X,y)

print("\n✅ Success! Model trained on", len(df), "records.")
print("Sample prediction (Income=5000, Loan=100, Credit=1):", 
      model.predict([[5000, 100, 1]])[0])