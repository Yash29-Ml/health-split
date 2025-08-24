import streamlit as st
import numpy as np
import pickle

def main():
    # Load models and scalers
    charges_model = pickle.load(open("charges_model.pkl", "rb"))
    risk_model = pickle.load(open("risk_model.pkl", "rb"))
    scaler_charges = pickle.load(open("scaler_charges.pkl", "rb"))
    scaler_risk = pickle.load(open("scaler_risk.pkl", "rb"))

    st.set_page_config(page_title="Insurance Prediction App", page_icon="💡", layout="centered")

    st.title("💡 Insurance Charges & Risk Prediction")
    st.write("This app predicts **Insurance Charges** and **Risk Level** based on user details.")

    # ---------------- Input Fields ----------------
    age = st.number_input("Age", min_value=18, max_value=100, step=1)
    sex = st.selectbox("Sex", ["male", "female"])
    bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, step=0.1)
    children = st.number_input("Number of Children", min_value=0, max_value=10, step=1)
    smoker = st.selectbox("Smoker", ["yes", "no"])
    region = st.selectbox("Region", ["southeast", "southwest", "northeast", "northwest"])

    # ---------------- Encode categorical values ----------------
    sex = 1 if sex == "male" else 0
    smoker = 1 if smoker == "yes" else 0
    region_map = {"southeast": 0, "southwest": 1, "northeast": 2, "northwest": 3}
    region = region_map[region]

    features = np.array([[age, sex, bmi, children, smoker, region]])

    # ---------------- Predictions ----------------
    if st.button("Predict"):
        # Charges Prediction
        features_charges = scaler_charges.transform(features)
        predicted_charges = charges_model.predict(features_charges)[0]

        # Risk Prediction
        features_risk = scaler_risk.transform(features)
        predicted_risk = risk_model.predict(features_risk)[0]

        # ---------------- Results ----------------
        st.success(f"💰 Estimated Insurance Charges: **${predicted_charges:.2f}**")
        st.info(f"⚠️ Predicted Risk Level: **{predicted_risk}**")

if __name__ == "__main__":
    main()
