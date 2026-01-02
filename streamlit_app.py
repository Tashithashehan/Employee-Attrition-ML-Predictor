import streamlit as st
import pandas as pd
import joblib

# Set page configuration
st.set_page_config(page_title="Employee Attrition Predictor", layout="centered")

# Task 1.1: Load the model safely using @st.cache_resource
@st.cache_resource
def load_model():
    """Loads the pre-trained scikit-learn pipeline."""
    try:
        model = joblib.load('employee_attrition_model.joblib')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Task 1.2: Display a clear title
st.title("📊 Employee Attrition Prediction App")
st.markdown("""
Predict whether an employee is likely to leave or stay based on their demographic and professional profile.
""")

model = load_model()

if model:
    # Task 1.3: Create user-friendly input widgets
    # Based on the notebook features: Education, JoiningYear, City, PaymentTier, Age, Gender, EverBenched, ExperienceInCurrentDomain
    
    st.header("Employee Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        education = st.selectbox("Education Level", options=["Bachelors", "Masters", "PHD"], help="Highest education level attained.")
        city = st.selectbox("City", options=["Bangalore", "Pune", "New Delhi"], help="City of residence/work.")
        gender = st.selectbox("Gender", options=["Male", "Female"])
        ever_benched = st.selectbox("Ever Benched", options=["No", "Yes"], help="Has the employee ever been on the bench (without a project)?")

    with col2:
        joining_year = st.number_input("Joining Year", min_value=2012, max_value=2018, value=2015, step=1)
        payment_tier = st.selectbox("Payment Tier", options=[1, 2, 3], index=2, help="1 is highest, 3 is lowest.")
        age = st.slider("Age", min_value=22, max_value=60, value=28)
        experience = st.number_input("Experience in Current Domain (Years)", min_value=0, max_value=20, value=3)

    # Task 1.4 & 1.5: Predict button and logic
    if st.button("Predict Attrition Status"):
        # Create a Pandas DataFrame for the input
        input_data = pd.DataFrame({
            'Education': [education],
            'JoiningYear': [joining_year],
            'City': [city],
            'PaymentTier': [payment_tier],
            'Age': [age],
            'Gender': [gender],
            'EverBenched': [ever_benched],
            'ExperienceInCurrentDomain': [experience]
        })

        # Task 1.6: Make prediction and display results
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        
        # Interpret prediction (assuming 1 = Leave, 0 = Stay based on notebook)
        result = "Leave" if prediction == 1 else "Stay"
        confidence = probabilities[1] if prediction == 1 else probabilities[0]
        
        st.divider()
        if prediction == 1:
            st.warning(f"### Prediction: The employee is likely to {result.upper()}")
        else:
            st.success(f"### Prediction: The employee is likely to {result.upper()}")
            
        st.info(f"**Confidence Level:** {confidence:.2%}")

else:
    st.warning("Please ensure 'employee_attrition_model.joblib' is in the same directory as this app.")