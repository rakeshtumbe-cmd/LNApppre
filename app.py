import streamlit as st
import pickle
import pandas as pd

# Load Model
model = pickle.load(open("loan_approval_model.pkl", "rb"))

st.title("🏦 Loan Approval Prediction")

st.write("Enter Applicant Details")

income = st.number_input(
    "Applicant Income (₹'000/month)",
    min_value=0
)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900
)

loan_amount = st.number_input(
    "Loan Amount (₹'000)",
    min_value=0
)

employment_years = st.number_input(
    "Employment Years",
    min_value=0
)

if st.button("Predict"):

    input_data = pd.DataFrame({
        "Income":[income],
        "CreditScore":[credit_score],
        "LoanAmount":[loan_amount],
        "EmploymentYears":[employment_years]
    })

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Rejected")
