import joblib
import pandas as pd
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Loan Approval Prediction System")

st.write(
    "Predict whether a loan application will be **Approved** or **Rejected** "
    "using a trained Random Forest Machine Learning model."
)

# Load Model
@st.cache_resource
def load_model():
    return joblib.load("loan_approval_model.pkl")

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Model file not found! Please upload 'loan_approval_model.pkl' to your GitHub repository."
    )
    st.stop()

# User Input Section
st.subheader("Enter Applicant Details")

income = st.number_input(
    "Applicant Income (₹'000 per month)",
    min_value=0.0,
    value=50.0,
    step=1.0,
)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=700,
)

loan_amount = st.number_input(
    "Loan Amount (₹'000)",
    min_value=0.0,
    value=250.0,
    step=1.0,
)

employment_years = st.number_input(
    "Employment Years",
    min_value=0,
    value=5,
    step=1,
)

# Prediction Button
if st.button("Predict Loan Status", type="primary"):

    input_df = pd.DataFrame({
        "Income": [income],
        "CreditScore": [credit_score],
        "LoanAmount": [loan_amount],
        "EmploymentYears": [employment_years]
    })

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    # Show Input Summary
    st.subheader("Applicant Details")

    st.dataframe(
        input_df,
        hide_index=True,
        use_container_width=True
    )
