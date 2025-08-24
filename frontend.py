import streamlit as st
import pickle
import numpy as np

def load_models():
    with open("../backend/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("../backend/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

def main():
    # Load model + scaler
    model, scaler = load_models()

    # Streamlit UI
    st.set_page_config(page_title="Health Risk & Charges Prediction", page_icon="🩺")
    st.title("🩺 Health Risk & Medical Charges Prediction")

    st.write("Enter patient details to predict medical charges and health risk level.")

    # Collect user inputs
    age = st.number_input("Age", min_value=1, max_value=100, value=30)
    bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=22.0)
    children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
    smoker = st.selectbox("Smoker", ["yes", "no"])
    region = st.selectbox("Region", ["southeast", "southwest", "northeast", "northwest"])

    # Encode categorical inputs
    smoker_val = 1 if smoker == "yes" else 0
    region_map = {"southeast": 0, "southwest": 1, "northeast": 2, "northwest": 3}
    region_val = region_map[region]

    # Prepare input for model
    input_data = np.array([[age, bmi, children, smoker_val, region_val]])
    input_data_scaled = scaler.transform(input_data)

    # Prediction button
    if st.button("🔮 Predict"):
        prediction = model.predict(input_data_scaled)[0]

        # Model must output [charges, risk_score]
        charges = prediction[0]
        risk_score = prediction[1]

        # Convert risk → %
        risk_percent = np.clip(risk_score, 0, 100)

        st.success(f"💰 Estimated Medical Charges: **{charges:,.2f}**")
        st.warning(f"⚠️ Predicted Health Risk Level: **{risk_percent:.2f}%**")

if __name__ == "__main__":
    main()
