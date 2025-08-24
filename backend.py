import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

# ------------------- Load Dataset -------------------
df = pd.read_csv("insurance.csv")

# Encode categorical columns
df['sex'] = LabelEncoder().fit_transform(df['sex'])
df['smoker'] = LabelEncoder().fit_transform(df['smoker'])
df['region'] = LabelEncoder().fit_transform(df['region'])

# ------------------- Charges Prediction (Regression) -------------------
X_charges = df.drop("charges", axis=1)
y_charges = df["charges"]

scaler_charges = StandardScaler()
X_charges_scaled = scaler_charges.fit_transform(X_charges)

X_train, X_test, y_train, y_test = train_test_split(
    X_charges_scaled, y_charges, test_size=0.2, random_state=42
)

# Decision Tree Regressor for Charges
charges_model = DecisionTreeRegressor(random_state=42, max_depth=6)
charges_model.fit(X_train, y_train)

# ------------------- Risk Prediction (Classification) -------------------
# Create a risk_level column based on charges
df["risk_level"] = pd.cut(
    df["charges"],
    bins=[0, 10000, 20000, np.inf],
    labels=["Low", "Medium", "High"]
)

X_risk = df.drop(["charges", "risk_level"], axis=1)
y_risk = df["risk_level"]

scaler_risk = StandardScaler()
X_risk_scaled = scaler_risk.fit_transform(X_risk)

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_risk_scaled, y_risk, test_size=0.2, random_state=42
)

# Decision Tree Classifier for Risk
risk_model = DecisionTreeClassifier(random_state=42, max_depth=6)
risk_model.fit(X_train_r, y_train_r)

# ------------------- Save Models -------------------
with open("charges_model.pkl", "wb") as f:
    pickle.dump(charges_model, f)

with open("risk_model.pkl", "wb") as f:
    pickle.dump(risk_model, f)

with open("scaler_charges.pkl", "wb") as f:
    pickle.dump(scaler_charges, f)

with open("scaler_risk.pkl", "wb") as f:
    pickle.dump(scaler_risk, f)

print(" Decision Tree Models and Scalers saved successfully!")
