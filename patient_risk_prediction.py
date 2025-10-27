import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Load local dataset
df = pd.read_csv('diabetes.csv')  # Make sure diabetes.csv is in the same folder

# Data cleaning
if df.isnull().any().any():
    df = df.fillna(df.median())

# Feature selection
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict & evaluate
preds = model.predict(X_test)
accuracy = accuracy_score(y_test, preds)
print(f'Accuracy: {accuracy:.2f}')
print(classification_report(y_test, preds))

# Save model
joblib.dump(model, 'diabetes_patient_risk_model.pkl')
